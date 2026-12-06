"""Daily US market credit spreads publisher for `an8rok-labs.signals_credit.v1_market_spreads`.

Fetches ICE BofA OAS (HY, IG, BBB) and Moody's long-history spreads (BAA10Y, AAA10Y)
from FRED (`fredgraph.csv` primary with automatic FRED REST API fallback via
`FRED_API_KEY`), computes strictly causal trailing 1Y (252d) and 3Y (756d) z-scores,
percentile ranks, and spread regimes, and archives history permanently in BigQuery via
idempotent `MERGE` on `trade_date`.
"""

from __future__ import annotations

import io
import logging
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)
# Suppress urllib3 retry URL logging so FRED api_key query parameters never appear in logs.
logging.getLogger("urllib3").setLevel(logging.ERROR)

DEFAULT_PROJECT_ID = "an8rok-labs"
DEFAULT_BQ_LOCATION = "US"
TARGET_DATASET = "signals_credit"
TARGET_TABLE = "v1_market_spreads"
CONTRACT_VERSION = "v1"
DEFAULT_DRY_RUN_PATH = Path("cache/v1_market_spreads_preview.parquet")

FRED_CSV_BASE_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_API_BASE_URL = "https://api.stlouisfed.org/fred/series/observations"
HISTORY_START_DATE = "1986-01-01"

# FRED series ID -> canonical base column prefix (all FRED inputs are reported in percent)
FRED_SPREAD_SERIES: dict[str, str] = {
    "BAMLH0A0HYM2": "hy_oas",        # ICE BofA US High Yield Index OAS
    "BAMLC0A0CM": "ig_oas",          # ICE BofA US Corporate Index OAS
    "BAMLC0A4CBBB": "bbb_oas",       # ICE BofA BBB US Corporate Index OAS
    "BAA10Y": "moodys_baa_10y",      # Moody's Seasoned Baa Corporate Bond minus 10Y Treasury
    "AAA10Y": "moodys_aaa_10y",      # Moody's Seasoned Aaa Corporate Bond minus 10Y Treasury
}

# Business-day forward-fill limit for minor 1-day holiday mismatches between feeds
MAX_HOLIDAY_FFILL_DAYS = 3

# Strictly causal rolling windows (trading days) and warmup minimums
WINDOW_1Y = 252
MIN_PERIODS_1Y = 126
WINDOW_3Y = 756
MIN_PERIODS_3Y = 252
Z_CLIP_BOUND = 3.0

# Exact 28-column Gold contract order
CONTRACT_COLUMNS: tuple[str, ...] = (
    "trade_date",
    "hy_oas_bps",
    "hy_oas_decimal",
    "ig_oas_bps",
    "ig_oas_decimal",
    "bbb_oas_bps",
    "bbb_oas_decimal",
    "moodys_baa_10y_bps",
    "moodys_baa_10y_decimal",
    "moodys_aaa_10y_bps",
    "moodys_aaa_10y_decimal",
    "hy_ig_spread_bps",
    "baa_aaa_spread_bps",
    "hy_oas_z_1y",
    "hy_oas_pctile_1y",
    "hy_oas_z_3y",
    "hy_oas_pctile_3y",
    "ig_oas_z_1y",
    "ig_oas_pctile_1y",
    "ig_oas_z_3y",
    "ig_oas_pctile_3y",
    "baa_10y_z_1y",
    "baa_10y_pctile_1y",
    "baa_10y_z_3y",
    "baa_10y_pctile_3y",
    "spread_regime",
    "contract_version",
    "published_at",
)

REQUIRED_CORE_BPS_COLUMNS: tuple[str, ...] = (
    "hy_oas_bps",
    "ig_oas_bps",
    "bbb_oas_bps",
    "moodys_baa_10y_bps",
    "moodys_aaa_10y_bps",
)

# Columns whose existing archived BigQuery values must be preserved via COALESCE if
# FRED's rolling window stops returning older historical dates for ICE BofA OAS.
_COALESCE_PRESERVE_COLUMNS: tuple[str, ...] = (
    "hy_oas_bps",
    "hy_oas_decimal",
    "ig_oas_bps",
    "ig_oas_decimal",
    "bbb_oas_bps",
    "bbb_oas_decimal",
    "moodys_baa_10y_bps",
    "moodys_baa_10y_decimal",
    "moodys_aaa_10y_bps",
    "moodys_aaa_10y_decimal",
    "hy_ig_spread_bps",
    "baa_aaa_spread_bps",
    "hy_oas_z_1y",
    "hy_oas_pctile_1y",
    "hy_oas_z_3y",
    "hy_oas_pctile_3y",
    "ig_oas_z_1y",
    "ig_oas_pctile_1y",
    "ig_oas_z_3y",
    "ig_oas_pctile_3y",
    "baa_10y_z_1y",
    "baa_10y_pctile_1y",
    "baa_10y_z_3y",
    "baa_10y_pctile_3y",
)


def _build_retry_session(
    total_retries: int = 4,
    backoff_factor: float = 0.8,
) -> requests.Session:
    """Create a requests Session with exponential backoff for transient FRED errors."""
    retry = Retry(
        total=total_retries,
        read=total_retries,
        connect=total_retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.headers.update({"User-Agent": "credit-rating-workbench/1.0"})
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _parse_fred_csv_text(csv_text: str, series_id: str) -> pd.DataFrame:
    """Parse FRED `fredgraph.csv` text into clean [trade_date, value_pct] rows."""
    if not csv_text or "<html" in csv_text[:512].lower():
        raise RuntimeError(f"FRED CSV response for '{series_id}' was empty or non-CSV HTML.")

    raw = pd.read_csv(io.StringIO(csv_text), na_values=[".", "", "NA", "NaN"])
    if raw.shape[1] < 2:
        raise RuntimeError(
            f"Unexpected FRED CSV schema for '{series_id}': columns={list(raw.columns)}"
        )

    date_col = next(
        (c for c in ("observation_date", "DATE", "date") if c in raw.columns),
        raw.columns[0],
    )
    val_col = series_id if series_id in raw.columns else raw.columns[1]

    df = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(raw[date_col], format="%Y-%m-%d", errors="coerce"),
            "value_pct": pd.to_numeric(raw[val_col], errors="coerce"),
        }
    )
    df = df.dropna(subset=["trade_date", "value_pct"])
    df = df.drop_duplicates(subset=["trade_date"], keep="last")
    df = df.sort_values("trade_date").reset_index(drop=True)
    if df.empty:
        raise RuntimeError(f"FRED CSV returned 0 valid observations for '{series_id}'.")
    df["value_pct"] = df["value_pct"].astype("float64")
    return df


def _fetch_fred_csv(
    series_id: str,
    session: requests.Session,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch a single FRED series via direct `fredgraph.csv` endpoint."""
    response = session.get(
        FRED_CSV_BASE_URL,
        params={"id": series_id},
        timeout=timeout,
    )
    response.raise_for_status()
    return _parse_fred_csv_text(response.text, series_id=series_id)


def _fetch_fred_rest_api(
    series_id: str,
    api_key: str,
    session: requests.Session,
    start_date: str = HISTORY_START_DATE,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch a single FRED series via the official FRED REST API (JSON)."""
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "observation_start": start_date,
    }
    response = session.get(FRED_API_BASE_URL, params=params, timeout=timeout)
    response.raise_for_status()
    payload = response.json()

    observations = payload.get("observations", [])
    records: list[tuple[str, float]] = []
    for obs in observations:
        raw_val = obs.get("value")
        if raw_val is None or raw_val == ".":
            continue
        try:
            numeric_val = float(raw_val)
        except (TypeError, ValueError):
            continue
        if np.isfinite(numeric_val):
            records.append((str(obs["date"]), numeric_val))

    if not records:
        raise RuntimeError(f"FRED REST API returned 0 valid observations for '{series_id}'.")

    df = pd.DataFrame(records, columns=["trade_date", "value_pct"])
    df["trade_date"] = pd.to_datetime(df["trade_date"], format="%Y-%m-%d", errors="coerce")
    df = df.dropna(subset=["trade_date"]).drop_duplicates(subset=["trade_date"], keep="last")
    df["value_pct"] = df["value_pct"].astype("float64")
    return df.sort_values("trade_date").reset_index(drop=True)


def fetch_fred_series(
    series_id: str,
    api_key: Optional[str] = None,
    session: Optional[requests.Session] = None,
    timeout: int = 30,
    csv_timeout: int = 10,
    prefer_rest_api: bool = False,
) -> pd.DataFrame:
    """Fetch a FRED series via `fredgraph.csv` with automatic FRED REST API fallback.

    Uses a fast-fail timeout/retry budget on `fredgraph.csv` when `FRED_API_KEY` is
    available so transient CSV stalls fail over promptly to the official FRED REST API.
    Never logs or interpolates `api_key` into exception messages.
    """
    resolved_key = (
        api_key.strip() if api_key is not None else os.environ.get("FRED_API_KEY", "").strip()
    )

    if prefer_rest_api and resolved_key:
        own_api_session = session is None
        api_http = session or _build_retry_session(total_retries=4, backoff_factor=0.8)
        try:
            return _fetch_fred_rest_api(
                series_id=series_id,
                api_key=resolved_key,
                session=api_http,
                timeout=timeout,
            )
        finally:
            if own_api_session:
                api_http.close()

    own_csv_session = session is None
    csv_http = session or _build_retry_session(
        total_retries=1 if resolved_key else 3,
        backoff_factor=0.5,
    )
    try:
        try:
            return _fetch_fred_csv(
                series_id=series_id,
                session=csv_http,
                timeout=csv_timeout if resolved_key else timeout,
            )
        except Exception as csv_exc:
            if not resolved_key:
                raise RuntimeError(
                    f"FRED CSV fetch failed for '{series_id}' ({type(csv_exc).__name__}: {csv_exc}) "
                    "and FRED_API_KEY is not set for REST API fallback."
                ) from csv_exc

            logger.warning(
                "FRED CSV fetch failed for '%s' (%s); falling back to FRED REST API.",
                series_id,
                type(csv_exc).__name__,
            )
            own_api_session = session is None
            api_http = session or _build_retry_session(total_retries=4, backoff_factor=0.8)
            try:
                return _fetch_fred_rest_api(
                    series_id=series_id,
                    api_key=resolved_key,
                    session=api_http,
                    timeout=timeout,
                )
            except Exception as api_exc:
                raise RuntimeError(
                    f"Both FRED CSV and FRED REST API failed for '{series_id}' "
                    f"(csv={type(csv_exc).__name__}, api={type(api_exc).__name__})."
                ) from None
            finally:
                if own_api_session:
                    api_http.close()
    finally:
        if own_csv_session:
            csv_http.close()


def fetch_all_spread_series(
    series_map: dict[str, str] = FRED_SPREAD_SERIES,
    api_key: Optional[str] = None,
    session: Optional[requests.Session] = None,
    timeout: int = 30,
) -> dict[str, pd.DataFrame]:
    """Fetch all required FRED credit spread series into a dict keyed by series ID.

    Attempts `fredgraph.csv` first; if CSV fails and falls back to the FRED REST API on an
    earlier series, uses the REST API directly for subsequent series in the same batch to
    avoid repeated CSV timeouts.
    """
    resolved_key = (
        api_key.strip() if api_key is not None else os.environ.get("FRED_API_KEY", "").strip()
    )
    results: dict[str, pd.DataFrame] = {}
    csv_degraded = False

    own_csv_session = session is None
    own_api_session = session is None
    csv_http = session or _build_retry_session(
        total_retries=1 if resolved_key else 3,
        backoff_factor=0.5,
    )
    api_http = session or _build_retry_session(total_retries=4, backoff_factor=0.8)

    try:
        for series_id in series_map:
            if csv_degraded and resolved_key:
                df = _fetch_fred_rest_api(
                    series_id=series_id,
                    api_key=resolved_key,
                    session=api_http,
                    timeout=timeout,
                )
            else:
                try:
                    df = _fetch_fred_csv(
                        series_id=series_id,
                        session=csv_http,
                        timeout=10 if resolved_key else timeout,
                    )
                except Exception as csv_exc:
                    if not resolved_key:
                        raise RuntimeError(
                            f"FRED CSV fetch failed for '{series_id}' "
                            f"({type(csv_exc).__name__}: {csv_exc}) and FRED_API_KEY is not set."
                        ) from csv_exc
                    logger.warning(
                        "FRED CSV failed for '%s' (%s); switching batch to FRED REST API fallback.",
                        series_id,
                        type(csv_exc).__name__,
                    )
                    csv_degraded = True
                    try:
                        df = _fetch_fred_rest_api(
                            series_id=series_id,
                            api_key=resolved_key,
                            session=api_http,
                            timeout=timeout,
                        )
                    except Exception as api_exc:
                        raise RuntimeError(
                            f"Both FRED CSV and FRED REST API failed for '{series_id}' "
                            f"(csv={type(csv_exc).__name__}, api={type(api_exc).__name__})."
                        ) from None

            if df.empty:
                raise RuntimeError(f"Partial-fetch guard: empty series returned for '{series_id}'.")
            results[series_id] = df
    finally:
        if own_csv_session:
            csv_http.close()
        if own_api_session:
            api_http.close()
    return results


def compute_causal_rolling_z(
    series: pd.Series,
    window: int,
    min_periods: int,
    clip_bound: float = Z_CLIP_BOUND,
) -> pd.Series:
    """Compute strictly causal trailing z-score clamped to [-clip_bound, +clip_bound].

    At index `t`, uses only observations in `[t - window + 1, t]`. Returns NaN whenever
    the current observation is NaN or fewer than `min_periods` valid points exist in the
    trailing window; returns 0.0 when a valid trailing window has zero variance.
    """
    vals = pd.to_numeric(series, errors="coerce").astype("float64")
    roll = vals.rolling(window=window, min_periods=min_periods, center=False)
    mean = roll.mean()
    std = roll.std(ddof=1)
    count = roll.count()

    valid_window = vals.notna() & (count >= min_periods)
    out = pd.Series(np.nan, index=vals.index, dtype="float64")

    nonzero_std = valid_window & std.notna() & (std > 1e-12)
    zero_std = valid_window & std.notna() & (std <= 1e-12)

    out.loc[nonzero_std] = np.clip(
        (vals.loc[nonzero_std] - mean.loc[nonzero_std]) / std.loc[nonzero_std],
        -clip_bound,
        clip_bound,
    )
    out.loc[zero_std] = 0.0
    return out


def compute_causal_rolling_pctile(
    series: pd.Series,
    window: int,
    min_periods: int,
) -> pd.Series:
    """Compute strictly causal trailing percentile rank in (0, 1] over `[t - window + 1, t]`."""
    vals = pd.to_numeric(series, errors="coerce").astype("float64")
    pct = vals.rolling(window=window, min_periods=min_periods, center=False).rank(pct=True)
    return pct.where(vals.notna(), np.nan).astype("float64")


def classify_spread_regime(z_score: Optional[float]) -> Optional[str]:
    """Classify 3-year credit spread z-score into institutional credit spread regimes."""
    if z_score is None or not np.isfinite(z_score):
        return None
    if z_score < -0.5:
        return "TIGHT"
    if z_score < 0.75:
        return "NEUTRAL"
    if z_score < 1.5:
        return "WIDENING"
    return "STRESSED"


def compute_market_spreads(
    raw_series: dict[str, pd.DataFrame],
    published_at: Optional[datetime] = None,
) -> pd.DataFrame:
    """Align raw FRED series to daily business calendar and compute derived credit signals."""
    missing_ids = [sid for sid in FRED_SPREAD_SERIES if sid not in raw_series]
    if missing_ids:
        raise ValueError(f"Partial-fetch guard: missing required FRED series {missing_ids}.")

    # Build wide frame indexed by sorted business dates where at least one series is populated
    aligned_series: dict[str, pd.Series] = {}
    for series_id, prefix in FRED_SPREAD_SERIES.items():
        sdf = raw_series[series_id]
        if sdf is None or sdf.empty:
            raise ValueError(f"Partial-fetch guard: series '{series_id}' is empty.")
        clean = sdf[["trade_date", "value_pct"]].copy()
        clean["trade_date"] = pd.to_datetime(clean["trade_date"], errors="coerce").dt.normalize()
        clean["value_pct"] = pd.to_numeric(clean["value_pct"], errors="coerce")
        clean = clean.dropna(subset=["trade_date", "value_pct"])
        # Restrict to weekday business calendar to prevent weekend month-end artifacts
        clean = clean[clean["trade_date"].dt.day_of_week < 5]
        clean = clean.drop_duplicates(subset=["trade_date"], keep="last").sort_values("trade_date")
        if clean.empty:
            raise ValueError(
                f"Partial-fetch guard: series '{series_id}' has 0 valid business-day observations."
            )
        aligned_series[prefix] = clean.set_index("trade_date")["value_pct"]

    wide = pd.DataFrame(aligned_series).sort_index()
    # Keep only business days where at least one raw series is observed before holiday ffill
    wide = wide.dropna(how="all")
    if wide.empty:
        raise ValueError("Partial-fetch guard: no populated business dates across spread series.")

    # Forward-fill minor 1-day holiday gaps up to 3 business days without bridging missing history
    wide = wide.ffill(limit=MAX_HOLIDAY_FFILL_DAYS)

    out = pd.DataFrame(index=wide.index)
    out.index.name = "trade_date"

    # Percent -> bps (* 100) and decimal (/ 100)
    for prefix in FRED_SPREAD_SERIES.values():
        pct = wide[prefix].astype("float64")
        out[f"{prefix}_bps"] = (pct * 100.0).round(4)
        out[f"{prefix}_decimal"] = (pct / 100.0).round(6)

    # Derived credit quality spreads (bps)
    out["hy_ig_spread_bps"] = (out["hy_oas_bps"] - out["ig_oas_bps"]).round(4)
    out["baa_aaa_spread_bps"] = (
        out["moodys_baa_10y_bps"] - out["moodys_aaa_10y_bps"]
    ).round(4)

    # Strictly causal 1Y (252d) and 3Y (756d) rolling z-scores and percentile ranks
    for src_col, stat_prefix in (
        ("hy_oas_bps", "hy_oas"),
        ("ig_oas_bps", "ig_oas"),
        ("moodys_baa_10y_bps", "baa_10y"),
    ):
        out[f"{stat_prefix}_z_1y"] = compute_causal_rolling_z(
            out[src_col], window=WINDOW_1Y, min_periods=MIN_PERIODS_1Y
        ).round(4)
        out[f"{stat_prefix}_pctile_1y"] = compute_causal_rolling_pctile(
            out[src_col], window=WINDOW_1Y, min_periods=MIN_PERIODS_1Y
        ).round(4)
        out[f"{stat_prefix}_z_3y"] = compute_causal_rolling_z(
            out[src_col], window=WINDOW_3Y, min_periods=MIN_PERIODS_3Y
        ).round(4)
        out[f"{stat_prefix}_pctile_3y"] = compute_causal_rolling_pctile(
            out[src_col], window=WINDOW_3Y, min_periods=MIN_PERIODS_3Y
        ).round(4)

    # Regime uses hy_oas_z_3y, falling back to baa_10y_z_3y for pre-OAS historical dates
    regime_z = out["hy_oas_z_3y"].where(out["hy_oas_z_3y"].notna(), out["baa_10y_z_3y"])
    out["spread_regime"] = pd.Series(
        [classify_spread_regime(val if pd.notna(val) else None) for val in regime_z],
        index=out.index,
        dtype="object",
    )

    pub_ts = pd.Timestamp(published_at or datetime.now(timezone.utc))
    if pub_ts.tzinfo is None:
        pub_ts = pub_ts.tz_localize("UTC")
    else:
        pub_ts = pub_ts.tz_convert("UTC")

    out["contract_version"] = CONTRACT_VERSION
    out["published_at"] = pub_ts

    result = out.reset_index()
    result["trade_date"] = pd.to_datetime(result["trade_date"]).dt.date
    return result[list(CONTRACT_COLUMNS)]


def validate_spreads_dataframe(df: pd.DataFrame) -> None:
    """Partial-fetch & integrity guard executed before any BigQuery staging or MERGE."""
    if df is None or df.empty:
        raise ValueError("Partial-fetch guard: market spreads DataFrame is empty; aborting MERGE.")

    missing_cols = [c for c in CONTRACT_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Market spreads DataFrame missing contract columns: {missing_cols}")

    if df["trade_date"].isna().any():
        raise ValueError("Market spreads DataFrame contains NULL trade_date values.")

    if df["trade_date"].duplicated().any():
        raise ValueError("Market spreads DataFrame contains duplicate trade_date keys.")

    for col in REQUIRED_CORE_BPS_COLUMNS:
        if df[col].notna().sum() == 0:
            raise ValueError(
                f"Partial-fetch guard: required column '{col}' has 0 non-null observations; aborting MERGE."
            )


def get_bigquery_schema() -> list[Any]:
    """Return the explicit BigQuery schema for `v1_market_spreads`."""
    from google.cloud import bigquery

    fields: list[bigquery.SchemaField] = [
        bigquery.SchemaField("trade_date", "DATE", mode="REQUIRED"),
    ]
    for col in CONTRACT_COLUMNS[1:]:
        if col in ("spread_regime",):
            fields.append(bigquery.SchemaField(col, "STRING", mode="NULLABLE"))
        elif col == "contract_version":
            fields.append(bigquery.SchemaField(col, "STRING", mode="REQUIRED"))
        elif col == "published_at":
            fields.append(bigquery.SchemaField(col, "TIMESTAMP", mode="REQUIRED"))
        else:
            fields.append(bigquery.SchemaField(col, "FLOAT64", mode="NULLABLE"))
    return fields


def build_merge_sql(target_table_id: str, staging_table_id: str) -> str:
    """Build idempotent BigQuery MERGE SQL that permanently archives historical OAS rows.

    Uses COALESCE(S.col, T.col) on spread & rolling metric columns so if FRED's rolling
    window stops returning older ICE BofA OAS dates (while Moody's BAA10Y still emits those
    trade_dates), previously archived OAS values in BigQuery are never overwritten with NULL.
    """
    update_clauses = [
        f"T.{col} = COALESCE(S.{col}, T.{col})" for col in _COALESCE_PRESERVE_COLUMNS
    ]
    # Preserve historical OAS-backed spread_regime if staging loses hy_oas_z_3y on an archived date
    update_clauses.append(
        "T.spread_regime = CASE "
        "WHEN S.hy_oas_z_3y IS NULL AND T.hy_oas_z_3y IS NOT NULL THEN T.spread_regime "
        "ELSE COALESCE(S.spread_regime, T.spread_regime) END"
    )
    update_clauses.append("T.contract_version = S.contract_version")
    update_clauses.append("T.published_at = S.published_at")

    insert_cols = ", ".join(CONTRACT_COLUMNS)
    insert_vals = ", ".join(f"S.{col}" for col in CONTRACT_COLUMNS)

    return (
        f"MERGE `{target_table_id}` AS T\n"
        f"USING `{staging_table_id}` AS S\n"
        f"ON T.trade_date = S.trade_date\n"
        f"WHEN MATCHED THEN\n"
        f"  UPDATE SET\n"
        f"    " + ",\n    ".join(update_clauses) + "\n"
        f"WHEN NOT MATCHED THEN\n"
        f"  INSERT ({insert_cols})\n"
        f"  VALUES ({insert_vals})"
    )


def _prepare_dataframe_for_bq(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce DATE, TIMESTAMP, FLOAT64, and nullable STRING columns cleanly for pyarrow."""
    out = df[list(CONTRACT_COLUMNS)].copy()
    out["trade_date"] = pd.to_datetime(out["trade_date"]).dt.date
    out["published_at"] = pd.to_datetime(out["published_at"], utc=True)
    out["contract_version"] = out["contract_version"].astype(str)
    out["spread_regime"] = out["spread_regime"].where(out["spread_regime"].notna(), None)
    for col in CONTRACT_COLUMNS:
        if col not in ("trade_date", "spread_regime", "contract_version", "published_at"):
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    return out


def merge_to_bigquery(
    df: pd.DataFrame,
    project_id: str = DEFAULT_PROJECT_ID,
    dataset_id: str = TARGET_DATASET,
    table_id: str = TARGET_TABLE,
    location: str = DEFAULT_BQ_LOCATION,
    client: Any = None,
) -> str:
    """Create (if needed) and idempotently MERGE `v1_market_spreads` via a staging table."""
    validate_spreads_dataframe(df)

    from google.cloud import bigquery

    bq = client or bigquery.Client(project=project_id, location=location)

    dataset_ref = bigquery.Dataset(f"{project_id}.{dataset_id}")
    dataset_ref.location = location
    bq.create_dataset(dataset_ref, exists_ok=True)

    schema = get_bigquery_schema()
    target_table_id = f"{project_id}.{dataset_id}.{table_id}"
    target_table = bigquery.Table(target_table_id, schema=schema)
    target_table.time_partitioning = bigquery.TimePartitioning(
        type_=bigquery.TimePartitioningType.MONTH,
        field="trade_date",
    )
    target_table.clustering_fields = ["trade_date"]
    bq.create_table(target_table, exists_ok=True)

    staging_table_id = f"{project_id}.{dataset_id}._stg_{table_id}_{uuid.uuid4().hex[:12]}"
    prepared_df = _prepare_dataframe_for_bq(df)

    try:
        staging_table = bigquery.Table(staging_table_id, schema=schema)
        staging_table.expires = datetime.now(timezone.utc) + timedelta(hours=1)
        bq.create_table(staging_table, exists_ok=True)

        load_config = bigquery.LoadJobConfig(
            schema=schema,
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
        )
        load_job = bq.load_table_from_dataframe(
            prepared_df,
            staging_table_id,
            job_config=load_config,
            location=location,
        )
        load_job.result()

        merge_sql = build_merge_sql(
            target_table_id=target_table_id,
            staging_table_id=staging_table_id,
        )
        merge_job = bq.query(merge_sql, location=location)
        merge_job.result()
    finally:
        bq.delete_table(staging_table_id, not_found_ok=True)

    return target_table_id


def publish_market_spreads(
    project_id: str = DEFAULT_PROJECT_ID,
    dataset_id: str = TARGET_DATASET,
    table_id: str = TARGET_TABLE,
    location: str = DEFAULT_BQ_LOCATION,
    dry_run: bool = False,
    dry_run_output: Path = DEFAULT_DRY_RUN_PATH,
    api_key: Optional[str] = None,
) -> pd.DataFrame:
    """End-to-end daily credit spreads publisher (supports `--dry-run` parquet preview)."""
    raw_series = fetch_all_spread_series(api_key=api_key)
    spreads_df = compute_market_spreads(raw_series)
    validate_spreads_dataframe(spreads_df)

    if dry_run:
        dry_run_output.parent.mkdir(parents=True, exist_ok=True)
        spreads_df.to_parquet(dry_run_output, index=False)
    else:
        merge_to_bigquery(
            spreads_df,
            project_id=project_id,
            dataset_id=dataset_id,
            table_id=table_id,
            location=location,
        )
    return spreads_df
