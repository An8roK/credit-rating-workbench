"""Unit tests for daily US market credit spreads publisher (`src/market_spreads.py`)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.market_spreads import (
    CONTRACT_COLUMNS,
    FRED_SPREAD_SERIES,
    Z_CLIP_BOUND,
    build_merge_sql,
    classify_spread_regime,
    compute_causal_rolling_pctile,
    compute_causal_rolling_z,
    compute_market_spreads,
    fetch_fred_series,
    merge_to_bigquery,
    validate_spreads_dataframe,
)


def _make_synthetic_raw_series(
    n_days: int = 900,
    oas_start_idx: int = 300,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Generate synthetic Moody's (full history) + ICE BofA OAS (later start) FRED series."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_days)

    baa = 2.10 + np.cumsum(rng.normal(0.0, 0.02, size=n_days))
    baa = np.clip(baa, 0.80, 6.00)
    aaa = np.clip(baa - 0.85 + rng.normal(0.0, 0.03, size=n_days), 0.30, 5.00)

    oas_dates = dates[oas_start_idx:]
    n_oas = len(oas_dates)
    hy = 4.20 + np.cumsum(rng.normal(0.0, 0.05, size=n_oas))
    hy = np.clip(hy, 2.00, 12.00)
    ig = np.clip(1.25 + 0.25 * (hy - 4.20) + rng.normal(0.0, 0.02, size=n_oas), 0.60, 4.50)
    bbb = np.clip(ig + 0.35 + rng.normal(0.0, 0.015, size=n_oas), 0.80, 5.50)

    return {
        "BAMLH0A0HYM2": pd.DataFrame({"trade_date": oas_dates, "value_pct": hy}),
        "BAMLC0A0CM": pd.DataFrame({"trade_date": oas_dates, "value_pct": ig}),
        "BAMLC0A4CBBB": pd.DataFrame({"trade_date": oas_dates, "value_pct": bbb}),
        "BAA10Y": pd.DataFrame({"trade_date": dates, "value_pct": baa}),
        "AAA10Y": pd.DataFrame({"trade_date": dates, "value_pct": aaa}),
    }


# ---------------------------------------------------------------------------
# 1. Conversion, Derived Spreads & Holiday Forward-Fill Guard
# ---------------------------------------------------------------------------
class TestConversionsAndCalendar:
    def test_percent_to_bps_and_decimal_conversion(self) -> None:
        """FRED percent values convert cleanly to bps (*100) and decimals (/100)."""
        dates = pd.bdate_range("2024-01-02", periods=5)
        raw = {
            "BAMLH0A0HYM2": pd.DataFrame({"trade_date": dates, "value_pct": [3.50, 3.60, 3.55, 3.70, 3.80]}),
            "BAMLC0A0CM": pd.DataFrame({"trade_date": dates, "value_pct": [1.00, 1.05, 1.02, 1.10, 1.15]}),
            "BAMLC0A4CBBB": pd.DataFrame({"trade_date": dates, "value_pct": [1.30, 1.35, 1.32, 1.40, 1.45]}),
            "BAA10Y": pd.DataFrame({"trade_date": dates, "value_pct": [1.90, 1.95, 1.92, 2.00, 2.05]}),
            "AAA10Y": pd.DataFrame({"trade_date": dates, "value_pct": [1.10, 1.12, 1.11, 1.15, 1.18]}),
        }
        pub_ts = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)
        out = compute_market_spreads(raw, published_at=pub_ts)

        assert list(out.columns) == list(CONTRACT_COLUMNS)
        assert len(out) == 5
        assert out.loc[0, "hy_oas_bps"] == pytest.approx(350.0)
        assert out.loc[0, "hy_oas_decimal"] == pytest.approx(0.0350)
        assert out.loc[0, "ig_oas_bps"] == pytest.approx(100.0)
        assert out.loc[0, "ig_oas_decimal"] == pytest.approx(0.0100)
        assert out.loc[0, "bbb_oas_bps"] == pytest.approx(130.0)
        assert out.loc[0, "bbb_oas_decimal"] == pytest.approx(0.0130)
        assert out.loc[0, "moodys_baa_10y_bps"] == pytest.approx(190.0)
        assert out.loc[0, "moodys_aaa_10y_bps"] == pytest.approx(110.0)
        assert out.loc[0, "hy_ig_spread_bps"] == pytest.approx(250.0)
        assert out.loc[0, "baa_aaa_spread_bps"] == pytest.approx(80.0)
        assert (out["contract_version"] == "v1").all()

    def test_holiday_ffill_limited_to_three_business_days_only(self) -> None:
        """Minor <=3-day holiday gaps forward-fill, while >3-day gaps & pre-history stay NaN."""
        dates = pd.bdate_range("2024-01-02", periods=15)
        full_vals = np.linspace(2.0, 2.5, len(dates))

        # HY OAS starts at index 2 (pre-history at 0..1 must remain NaN),
        # has a 2-day holiday gap at indices 4..5 (must ffill),
        # and a 5-day missing gap at indices 8..12 (indices 8..10 ffill, 11..12 stay NaN).
        hy_keep_idx = [2, 3, 6, 7, 13, 14]
        hy_df = pd.DataFrame(
            {"trade_date": dates[hy_keep_idx], "value_pct": [4.0, 4.1, 4.2, 4.3, 4.8, 4.9]}
        )

        raw = {
            "BAMLH0A0HYM2": hy_df,
            "BAMLC0A0CM": pd.DataFrame({"trade_date": dates, "value_pct": full_vals * 0.5}),
            "BAMLC0A4CBBB": pd.DataFrame({"trade_date": dates, "value_pct": full_vals * 0.65}),
            "BAA10Y": pd.DataFrame({"trade_date": dates, "value_pct": full_vals}),
            "AAA10Y": pd.DataFrame({"trade_date": dates, "value_pct": full_vals * 0.6}),
        }
        out = compute_market_spreads(raw)

        # Pre-history remains NaN
        assert pd.isna(out.loc[0, "hy_oas_bps"])
        assert pd.isna(out.loc[1, "hy_oas_bps"])
        # 2-day holiday gap filled from index 3 (4.1% = 410 bps)
        assert out.loc[4, "hy_oas_bps"] == pytest.approx(410.0)
        assert out.loc[5, "hy_oas_bps"] == pytest.approx(410.0)
        # 5-day gap: first 3 days filled from index 7 (4.3% = 430 bps), days 4 & 5 stay NaN
        assert out.loc[8, "hy_oas_bps"] == pytest.approx(430.0)
        assert out.loc[10, "hy_oas_bps"] == pytest.approx(430.0)
        assert pd.isna(out.loc[11, "hy_oas_bps"])
        assert pd.isna(out.loc[12, "hy_oas_bps"])


# ---------------------------------------------------------------------------
# 2. Causal Rolling Z-Scores, Percentile Ranks & No-Lookahead Leakage Test
# ---------------------------------------------------------------------------
class TestCausalRollingStats:
    def test_no_lookahead_leakage_under_future_shock(self) -> None:
        """Injecting a massive future shock must not alter any historical z-score, pctile, or regime."""
        raw_base = _make_synthetic_raw_series(n_days=1150, oas_start_idx=150, seed=101)
        shock_pos_in_full = 1000
        shock_date = pd.Timestamp(raw_base["BAA10Y"].iloc[shock_pos_in_full]["trade_date"]).date()

        raw_shocked = {k: v.copy() for k, v in raw_base.items()}
        for sid in FRED_SPREAD_SERIES:
            mask = pd.to_datetime(raw_shocked[sid]["trade_date"]).dt.date >= shock_date
            # +50 percentage points (+5,000 bps) regime-shattering future shock
            raw_shocked[sid].loc[mask, "value_pct"] += 50.0

        pub_ts = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)
        out_base = compute_market_spreads(raw_base, published_at=pub_ts)
        out_shocked = compute_market_spreads(raw_shocked, published_at=pub_ts)

        pre_base = out_base[out_base["trade_date"] < shock_date].reset_index(drop=True)
        pre_shocked = out_shocked[out_shocked["trade_date"] < shock_date].reset_index(drop=True)

        assert len(pre_base) == shock_pos_in_full
        pd.testing.assert_frame_equal(pre_base, pre_shocked, check_exact=True)

        # Post-shock date itself must reflect the clamped +3.0 STRESSED spike
        post_row = out_shocked[out_shocked["trade_date"] == shock_date].iloc[0]
        assert post_row["hy_oas_z_3y"] == pytest.approx(Z_CLIP_BOUND)
        assert post_row["hy_oas_pctile_3y"] == pytest.approx(1.0)
        assert post_row["spread_regime"] == "STRESSED"

    def test_z_score_clamping_and_constant_series_stability(self) -> None:
        """Extreme spikes clamp cleanly to [-3, +3]; constant series yields z=0 without division error."""
        const = pd.Series([300.0] * 300)
        z_const = compute_causal_rolling_z(const, window=252, min_periods=126)
        assert pd.isna(z_const.iloc[124])
        assert z_const.iloc[125:].eq(0.0).all()

        # Construct a series with a tiny noise floor followed by a +100 sigma jump
        vals = pd.Series([300.0 + (i % 2) * 0.1 for i in range(260)] + [5000.0, -5000.0])
        z_vals = compute_causal_rolling_z(vals, window=252, min_periods=126)
        pct_vals = compute_causal_rolling_pctile(vals, window=252, min_periods=126)

        assert z_vals.iloc[260] == pytest.approx(Z_CLIP_BOUND)
        assert z_vals.iloc[261] == pytest.approx(-Z_CLIP_BOUND)
        assert pct_vals.iloc[260] == pytest.approx(1.0)
        assert 0.0 < pct_vals.iloc[261] <= 1.0 / 252.0 + 1e-9
        assert (z_vals.dropna().abs() <= Z_CLIP_BOUND).all()


# ---------------------------------------------------------------------------
# 3. Spread Regime Classification & Historical Fallback
# ---------------------------------------------------------------------------
class TestSpreadRegime:
    @pytest.mark.parametrize(
        ("z_val", "expected"),
        [
            (-2.5, "TIGHT"),
            (-0.5001, "TIGHT"),
            (-0.5, "NEUTRAL"),
            (0.0, "NEUTRAL"),
            (0.7499, "NEUTRAL"),
            (0.75, "WIDENING"),
            (1.4999, "WIDENING"),
            (1.5, "STRESSED"),
            (3.0, "STRESSED"),
            (None, None),
            (float("nan"), None),
        ],
    )
    def test_regime_boundaries(self, z_val: float | None, expected: str | None) -> None:
        assert classify_spread_regime(z_val) == expected

    def test_pre_oas_historical_fallback_to_baa_10y_z_3y(self) -> None:
        """Before ICE BofA OAS exists, spread_regime falls back to baa_10y_z_3y."""
        raw = _make_synthetic_raw_series(n_days=900, oas_start_idx=500, seed=7)
        out = compute_market_spreads(raw)

        # Between index 252 (BAA10Y 3Y warmup complete) and 499 (pre-OAS):
        # hy_oas_z_3y is NaN, baa_10y_z_3y is populated, and spread_regime matches baa_10y_z_3y.
        pre_oas_active = out.iloc[260:495]
        assert pre_oas_active["hy_oas_z_3y"].isna().all()
        assert pre_oas_active["baa_10y_z_3y"].notna().all()
        expected_regimes = [classify_spread_regime(z) for z in pre_oas_active["baa_10y_z_3y"]]
        assert pre_oas_active["spread_regime"].tolist() == expected_regimes

        # Once hy_oas_z_3y warms up (>= 500 + 252 = 752), spread_regime follows hy_oas_z_3y.
        oas_active = out.iloc[760:]
        assert oas_active["hy_oas_z_3y"].notna().all()
        expected_oas_regimes = [classify_spread_regime(z) for z in oas_active["hy_oas_z_3y"]]
        assert oas_active["spread_regime"].tolist() == expected_oas_regimes


# ---------------------------------------------------------------------------
# 4. FRED Fetching Fallback & Partial-Fetch Guard
# ---------------------------------------------------------------------------
class TestFredFetchAndGuards:
    def test_csv_primary_and_rest_api_fallback_without_leaking_key(self) -> None:
        """Primary CSV succeeds directly; on CSV failure, falls back cleanly to FRED REST API."""
        csv_resp = MagicMock()
        csv_resp.text = "observation_date,BAA10Y\n2026-12-01,1.85\n2026-12-02,.\n2026-12-03,1.90\n"
        csv_resp.raise_for_status = MagicMock()

        sess_ok = MagicMock()
        sess_ok.get.return_value = csv_resp
        df_csv = fetch_fred_series("BAA10Y", api_key="", session=sess_ok)
        assert len(df_csv) == 2
        assert df_csv["value_pct"].tolist() == pytest.approx([1.85, 1.90])

        # Now fail CSV (HTML error page) and succeed via REST API fallback
        bad_csv = MagicMock()
        bad_csv.text = "<html><body>Rate limited</body></html>"
        bad_csv.raise_for_status = MagicMock()

        api_resp = MagicMock()
        api_resp.raise_for_status = MagicMock()
        api_resp.json.return_value = {
            "observations": [
                {"date": "2026-12-01", "value": "3.12"},
                {"date": "2026-12-02", "value": "."},
                {"date": "2026-12-03", "value": "3.18"},
            ]
        }

        sess_fallback = MagicMock()
        sess_fallback.get.side_effect = [bad_csv, api_resp]
        df_api = fetch_fred_series("BAMLH0A0HYM2", api_key="secret_demo_key_123", session=sess_fallback)
        assert len(df_api) == 2
        assert df_api["value_pct"].tolist() == pytest.approx([3.12, 3.18])
        assert sess_fallback.get.call_count == 2

        # When both fail, exception must NOT leak the API key
        sess_both_fail = MagicMock()
        sess_both_fail.get.side_effect = [RuntimeError("csv boom"), RuntimeError("api boom")]
        with pytest.raises(RuntimeError) as exc_info:
            fetch_fred_series("BAMLH0A0HYM2", api_key="SUPER_SECRET_KEY_XYZ", session=sess_both_fail)
        assert "SUPER_SECRET_KEY_XYZ" not in str(exc_info.value)

    def test_partial_fetch_guard_blocks_empty_merge(self) -> None:
        """Empty DataFrame or all-null required series raises before touching BigQuery."""
        mock_bq = MagicMock()
        empty_df = pd.DataFrame(columns=list(CONTRACT_COLUMNS))
        with pytest.raises(ValueError, match="Partial-fetch guard"):
            merge_to_bigquery(empty_df, client=mock_bq)
        mock_bq.create_dataset.assert_not_called()
        mock_bq.load_table_from_dataframe.assert_not_called()
        mock_bq.query.assert_not_called()

        # Also guard against all-null HY OAS column
        raw = _make_synthetic_raw_series(n_days=20, oas_start_idx=0, seed=3)
        df = compute_market_spreads(raw)
        df["hy_oas_bps"] = np.nan
        with pytest.raises(ValueError, match="hy_oas_bps"):
            validate_spreads_dataframe(df)


# ---------------------------------------------------------------------------
# 5. BigQuery MERGE Idempotency & Permanent Archive Preservation
# ---------------------------------------------------------------------------
class _FakeBQJob:
    def result(self) -> None:
        return None


class _InMemoryMergeBigQueryClient:
    """Simulated BigQuery client executing staging load, MERGE COALESCE semantics, and cleanup."""

    def __init__(self) -> None:
        self.datasets: set[str] = set()
        self.tables: dict[str, pd.DataFrame] = {}
        self.merge_sqls: list[str] = []
        self.deleted_tables: list[str] = []

    def create_dataset(self, dataset: Any, exists_ok: bool = True) -> Any:
        self.datasets.add(dataset.dataset_id)
        return dataset

    def create_table(self, table: Any, exists_ok: bool = True) -> Any:
        tid = f"{table.project}.{table.dataset_id}.{table.table_id}"
        if tid not in self.tables:
            self.tables[tid] = pd.DataFrame(columns=list(CONTRACT_COLUMNS))
        return table

    def load_table_from_dataframe(
        self,
        df: pd.DataFrame,
        destination: str,
        job_config: Any = None,
        location: str | None = None,
    ) -> _FakeBQJob:
        self.tables[destination] = df.copy().reset_index(drop=True)
        return _FakeBQJob()

    def query(self, sql: str, location: str | None = None) -> _FakeBQJob:
        self.merge_sqls.append(sql)
        # Parse target and staging table IDs from MERGE `<target>` AS T\nUSING `<staging>` AS S
        lines = [ln.strip() for ln in sql.splitlines()]
        target_id = lines[0].split("`")[1]
        staging_id = lines[1].split("`")[1]

        target_df = self.tables[target_id]
        staging_df = self.tables[staging_id]

        target_by_date: dict[Any, dict[str, Any]] = {
            row["trade_date"]: row for row in target_df.to_dict(orient="records")
        }
        for s_row in staging_df.to_dict(orient="records"):
            td = s_row["trade_date"]
            if td in target_by_date:
                t_row = target_by_date[td]
                updated = dict(t_row)
                for col in CONTRACT_COLUMNS:
                    if col in ("trade_date",):
                        continue
                    elif col == "spread_regime":
                        if pd.isna(s_row["hy_oas_z_3y"]) and pd.notna(t_row["hy_oas_z_3y"]):
                            updated[col] = t_row[col]
                        else:
                            updated[col] = s_row[col] if pd.notna(s_row[col]) else t_row[col]
                    elif col in ("contract_version", "published_at"):
                        updated[col] = s_row[col]
                    else:
                        updated[col] = s_row[col] if pd.notna(s_row[col]) else t_row[col]
                target_by_date[td] = updated
            else:
                target_by_date[td] = dict(s_row)

        merged_rows = sorted(target_by_date.values(), key=lambda r: r["trade_date"])
        self.tables[target_id] = pd.DataFrame(merged_rows, columns=list(CONTRACT_COLUMNS))
        return _FakeBQJob()

    def delete_table(self, table_id: str, not_found_ok: bool = True) -> None:
        self.deleted_tables.append(table_id)
        self.tables.pop(table_id, None)


class TestBigQueryMergeIdempotency:
    def test_merge_sql_preserves_history_without_delete(self) -> None:
        sql = build_merge_sql(
            "an8rok-labs.signals_credit.v1_market_spreads",
            "an8rok-labs.signals_credit._stg_test",
        )
        assert "MERGE `an8rok-labs.signals_credit.v1_market_spreads` AS T" in sql
        assert "ON T.trade_date = S.trade_date" in sql
        assert "COALESCE(S.hy_oas_bps, T.hy_oas_bps)" in sql
        assert "WHEN NOT MATCHED THEN" in sql
        assert "DELETE" not in sql.upper()

    def test_merge_is_idempotent_and_preserves_archived_oas_rows(self) -> None:
        """Repeated MERGEs produce identical rows; rolling FRED OAS drop never wipes archived OAS."""
        fake_bq = _InMemoryMergeBigQueryClient()
        raw_full = _make_synthetic_raw_series(n_days=320, oas_start_idx=0, seed=19)
        df_run1 = compute_market_spreads(
            raw_full, published_at=datetime(2026, 12, 6, 10, 0, tzinfo=timezone.utc)
        )

        target_id = merge_to_bigquery(df_run1, client=fake_bq)
        snap_after_1 = fake_bq.tables[target_id].copy()
        assert len(snap_after_1) == len(df_run1)
        assert len(fake_bq.deleted_tables) == 1

        # Re-run exact same dataset -> idempotent row count & identical spread values
        merge_to_bigquery(df_run1, client=fake_bq)
        snap_after_2 = fake_bq.tables[target_id].copy()
        assert len(snap_after_2) == len(snap_after_1)
        pd.testing.assert_frame_equal(snap_after_1, snap_after_2)

        # Simulate FRED's rolling window dropping the first 50 days of ICE BofA OAS while
        # Moody's BAA10Y/AAA10Y still emit those trade_dates -> archived OAS must stay intact!
        df_run3 = df_run1.copy()
        oas_cols = [
            "hy_oas_bps",
            "hy_oas_decimal",
            "ig_oas_bps",
            "ig_oas_decimal",
            "bbb_oas_bps",
            "bbb_oas_decimal",
            "hy_ig_spread_bps",
            "hy_oas_z_1y",
            "hy_oas_pctile_1y",
            "hy_oas_z_3y",
            "hy_oas_pctile_3y",
            "ig_oas_z_1y",
            "ig_oas_pctile_1y",
            "ig_oas_z_3y",
            "ig_oas_pctile_3y",
        ]
        df_run3.loc[:49, oas_cols] = np.nan
        df_run3["published_at"] = pd.Timestamp(datetime(2026, 12, 13, 10, 0, tzinfo=timezone.utc))

        merge_to_bigquery(df_run3, client=fake_bq)
        snap_after_3 = fake_bq.tables[target_id].copy()

        assert len(snap_after_3) == len(snap_after_1)
        # All 50 historical ICE BofA OAS rows are permanently preserved in BigQuery!
        assert snap_after_3.loc[:49, "hy_oas_bps"].notna().all()
        pd.testing.assert_series_equal(
            snap_after_3.loc[:49, "hy_oas_bps"],
            snap_after_1.loc[:49, "hy_oas_bps"],
        )
        # Staging tables were cleaned up after every run
        assert len(fake_bq.deleted_tables) == 3
        assert len(fake_bq.tables) == 1
