"""Batch credit-risk publisher for `an8rok-labs.signals_credit.v1_default_risk`.

Combines Track 1 (frozen OrdinalLogistic fundamental scorecard mapped to S&P 1Y
empirical default rates, with template guards for Financials and US REITs) and
Track 2 (currency-invariant Merton/KMV structural DtD/PD) across the 192-equity
warehouse in `an8rok-labs.equity_marts` / `equity_core`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd

from src.data import (
    COL_CURR_RATIO,
    COL_GCA,
    COL_INC_GROWTH,
    COL_INT_COV,
    COL_INTEREST,
    COL_MACRO,
    COL_NETWORTH,
    COL_OP_CYCLE,
    COL_PAT,
    COL_PAT_GROWTH,
    COL_PAT_MARGIN,
    COL_PBILDT,
    COL_PBILDT_MARGIN,
    COL_QUICK_RATIO,
    COL_ROCE,
    COL_SECTOR,
    COL_TCE,
    COL_TOI,
    RATING_LADDER,
)
from src.merton import (
    PD_MAX,
    PD_MIN,
    TEMPLATE_CORPORATE,
    TEMPLATE_FINANCIAL,
    TEMPLATE_REIT,
    compute_equity_volatility,
    solve_merton_kmv,
)
from src.modeling import score_company_record

DEFAULT_PROJECT_ID = "an8rok-labs"
DEFAULT_BQ_LOCATION = "US"
TARGET_DATASET = "signals_credit"
TARGET_TABLE = "v1_default_risk"
CONTRACT_VERSION = "v1"
LGD_BASELINE = 0.60
MIN_FUNDAMENTAL_COVERAGE = 0.50
DEFAULT_BUNDLE_PATH = Path("artifacts/model_bundle.joblib")
DEFAULT_DRY_RUN_PATH = Path("cache/v1_default_risk_preview.parquet")

# Exact 28-column Gold contract order
CONTRACT_COLUMNS: tuple[str, ...] = (
    "as_of_date",
    "price_date",
    "ttm_period_end_date",
    "security_id",
    "ticker",
    "company_name",
    "market",
    "currency",
    "canonical_sector",
    "analysis_template",
    "scoring_method",
    "is_template_guarded",
    "pd_12m",
    "pd_12m_fundamental",
    "pd_12m_merton",
    "distance_to_default",
    "equity_vol_252d",
    "expected_credit_loss_1y",
    "distress_tier",
    "credit_risk_z",
    "shadow_notch",
    "shadow_rating",
    "p_ig",
    "fundamental_feature_coverage_pct",
    "merton_status",
    "dq_passed",
    "contract_version",
    "published_at",
)

# 11-sector US GICS -> NSE (Sector, Macro Industry) crosswalk
GICS_TO_NSE_CROSSWALK: dict[str, tuple[str, str]] = {
    "Communication Services": ("Telecommunication", "Telecommunication"),
    "Consumer Discretionary": ("Consumer Durables", "Consumer Discretionary"),
    "Consumer Staples": ("Fast Moving Consumer Goods", "Fast Moving Consumer Goods"),
    "Energy": ("Oil, Gas & Consumable Fuels", "Energy"),
    "Financials": ("Financial Services", "Financial Services"),
    "Health Care": ("Healthcare", "Healthcare"),
    "Industrials": ("Capital Goods", "Industrials"),
    "Information Technology": ("Information Technology", "Information Technology"),
    "Materials": ("Chemicals", "Commodities"),
    "Real Estate": ("Realty", "Consumer Discretionary"),
    "Utilities": ("Power", "Utilities"),
}

# S&P Global 1981-2024 1Y empirical corporate default rate anchors (1-based notches)
_SP_PD_ANCHOR_NOTCHES = np.array([1, 3, 6, 9, 12, 15, 17, 18], dtype=float)
_SP_PD_ANCHOR_RATES = np.array(
    [0.0001, 0.0002, 0.0005, 0.0014, 0.0056, 0.0293, 0.2612, 1.0000], dtype=float
)


def build_notch_pd_1y_curve() -> np.ndarray:
    """Return strictly monotonic 18-notch 1-year PD curve log-interpolated from S&P anchors."""
    notches = np.arange(1, len(RATING_LADDER) + 1, dtype=float)
    log_pds = np.interp(notches, _SP_PD_ANCHOR_NOTCHES, np.log(_SP_PD_ANCHOR_RATES))
    pds = np.exp(log_pds)
    # Pin exact anchors to avoid floating-point drift
    for notch, rate in zip(_SP_PD_ANCHOR_NOTCHES.astype(int), _SP_PD_ANCHOR_RATES):
        pds[notch - 1] = rate
    return pds


NOTCH_PD_1Y_ARRAY: np.ndarray = build_notch_pd_1y_curve()
NOTCH_PD_1Y_MAP: dict[str, float] = {
    rating: float(pd_val) for rating, pd_val in zip(RATING_LADDER, NOTCH_PD_1Y_ARRAY)
}


def map_probs_18_to_pd_12m(probs_18: np.ndarray) -> float:
    """Map an 18-notch probability distribution to bounded 12-month fundamental PD."""
    probs = np.asarray(probs_18, dtype=float)
    if probs.shape != (len(RATING_LADDER),):
        raise ValueError(
            f"Expected probs_18 shape ({len(RATING_LADDER)},), got {probs.shape}"
        )
    raw_pd = float(np.dot(probs, NOTCH_PD_1Y_ARRAY))
    return float(np.clip(raw_pd, PD_MIN, PD_MAX))


def is_template_guarded_issuer(market: str, analysis_template: str) -> bool:
    """Guard Financials (all markets) and US REITs from corporate scorecard scoring."""
    if analysis_template == TEMPLATE_FINANCIAL:
        return True
    if analysis_template == TEMPLATE_REIT and str(market).upper() == "US":
        return True
    return False


def classify_distress_tier(pd_12m: Optional[float]) -> Optional[str]:
    """Bucket headline 12m PD into institutional distress tiers."""
    if pd_12m is None or not np.isfinite(pd_12m):
        return None
    if pd_12m < 0.005:
        return "LOW"
    if pd_12m < 0.02:
        return "WATCH"
    if pd_12m < 0.05:
        return "ELEVATED"
    return "DISTRESSED"


def _to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _to_inr_crore(
    value: Optional[float], market: str, usdinr_rate: float
) -> Optional[float]:
    """Convert raw local currency monetary amounts to INR Rs. crore (1e7 INR)."""
    if value is None:
        return None
    if str(market).upper() == "US":
        return float(value * usdinr_rate / 1e7)
    return float(value / 1e7)


def _resolve_nse_taxonomy(
    market: str,
    canonical_sector: Optional[str],
    native_sector: Optional[str],
    native_macro_sector: Optional[str],
) -> tuple[str, str]:
    """Map issuer sector taxonomy into NSE (sector, macro_industry) strings."""
    if str(market).upper() == "IN" and native_sector and native_macro_sector:
        return str(native_sector).strip(), str(native_macro_sector).strip()

    key = str(canonical_sector or native_sector or "").strip()
    if key in GICS_TO_NSE_CROSSWALK:
        return GICS_TO_NSE_CROSSWALK[key]

    return (
        str(native_sector or canonical_sector or "Unknown"),
        str(native_macro_sector or canonical_sector or "Unknown"),
    )


def _extract_debt_inputs(
    row: pd.Series,
) -> tuple[Optional[float], Optional[float], Optional[float], bool]:
    """Extract (std, ltd, explicit_total_debt, debt_observed) without hiding missing debt.

    Distinguishes legitimately debt-free corporates (STD=NULL, LTD=NULL, no positive
    interest expense, intact revenue & equity) from XBRL/vendor missing-debt records
    (e.g., financials or leveraged issuers carrying material interest expense).
    """
    std = _to_float(row.get("short_term_debt"))
    ltd = _to_float(row.get("long_term_debt"))
    interest = _to_float(row.get("interest_expense"))
    revenue = _to_float(row.get("revenue"))
    equity = _to_float(row.get("total_equity_total"))
    if equity is None:
        equity = _to_float(row.get("total_equity_parent"))
    template = str(row.get("analysis_template") or "")

    if std is not None or ltd is not None:
        std_clean = max(0.0, std) if std is not None else None
        ltd_clean = max(0.0, ltd) if ltd is not None else None
        tot = (std_clean or 0.0) + (ltd_clean or 0.0)
        return std_clean, ltd_clean, tot, True

    # Corporate zero-debt inference: only when income statement & equity are intact
    # and there is no positive interest expense signaling unreported funded debt.
    if (
        template == TEMPLATE_CORPORATE
        and revenue is not None
        and equity is not None
        and (interest is None or interest <= 0.0)
    ):
        return 0.0, 0.0, 0.0, True

    return None, None, None, False


def build_fundamental_record(
    row: pd.Series,
    usdinr_rate: float,
) -> tuple[pd.DataFrame, float]:
    """Map a warehouse row into a single-row scorecard DataFrame and feature coverage ratio.

    Returns `(record_df, coverage_pct)` where `coverage_pct` is the fraction of the 19
    deterministic base features backed by observed financials (never silently counting
    zero-imputed missing debt/interest/scale fields as observed).
    """
    market = str(row.get("market") or "US").upper()
    nse_sector, nse_macro = _resolve_nse_taxonomy(
        market=market,
        canonical_sector=row.get("canonical_sector"),
        native_sector=row.get("native_sector"),
        native_macro_sector=row.get("native_macro_sector"),
    )

    rev = _to_float(row.get("revenue"))
    cogs = _to_float(row.get("cogs"))
    ebit = _to_float(row.get("ebit"))
    da = _to_float(row.get("da"))
    interest = _to_float(row.get("interest_expense"))
    ni = _to_float(row.get("net_income"))
    eq = _to_float(row.get("total_equity_total"))
    if eq is None:
        eq = _to_float(row.get("total_equity_parent"))
    curr_assets = _to_float(row.get("current_assets"))
    curr_liab = _to_float(row.get("current_liabilities"))
    receivables = _to_float(row.get("receivables"))
    inventory = _to_float(row.get("inventory"))
    payables = _to_float(row.get("payables"))
    prior_rev = _to_float(row.get("prior_fy_revenue"))
    prior_ni = _to_float(row.get("prior_fy_net_income"))

    std_local, ltd_local, tot_debt_local, debt_observed = _extract_debt_inputs(row)

    # Monetary flows/balances in INR Rs. crore
    rev_cr = _to_inr_crore(rev, market, usdinr_rate)
    eq_cr = _to_inr_crore(eq, market, usdinr_rate)
    interest_cr = _to_inr_crore(interest, market, usdinr_rate)
    ni_cr = _to_inr_crore(ni, market, usdinr_rate)

    if ebit is not None and da is not None:
        pbildt_local: Optional[float] = ebit + da
    elif ebit is not None:
        pbildt_local = ebit
    else:
        pbildt_local = None
    pbildt_cr = _to_inr_crore(pbildt_local, market, usdinr_rate)

    if ni is not None and da is not None:
        gca_local: Optional[float] = ni + da
    elif ni is not None:
        gca_local = ni
    else:
        gca_local = None
    gca_cr = _to_inr_crore(gca_local, market, usdinr_rate)

    if debt_observed and tot_debt_local is not None:
        imp_td_cr: Optional[float] = _to_inr_crore(tot_debt_local, market, usdinr_rate)
        imp_term_cr: Optional[float] = _to_inr_crore(
            ltd_local if ltd_local is not None else 0.0, market, usdinr_rate
        )
    else:
        # Leave NaN when debt is missing so compute_base_features never inflates
        # gca_to_debt / pbildt_to_debt to the +5.0 AAA ceiling via zero-imputation.
        imp_td_cr = None
        imp_term_cr = None

    if eq_cr is not None and imp_td_cr is not None:
        tce_cr: Optional[float] = eq_cr + imp_td_cr
    elif eq_cr is not None:
        tce_cr = eq_cr
    else:
        tce_cr = None

    # Margins & ROCE (%)
    pbildt_margin = (
        (pbildt_local / rev) * 100.0
        if pbildt_local is not None and rev is not None and rev > 0.0
        else None
    )
    pat_margin = (
        (ni / rev) * 100.0
        if ni is not None and rev is not None and rev > 0.0
        else None
    )
    ebit_cr = _to_inr_crore(ebit, market, usdinr_rate)
    roce = (
        (ebit_cr / tce_cr) * 100.0
        if ebit_cr is not None and tce_cr is not None and tce_cr > 1.0
        else None
    )

    # Interest coverage (times) — guard missing interest on leveraged firms
    if interest is not None and interest > 0.0 and pbildt_local is not None:
        int_cov: Optional[float] = pbildt_local / interest
    elif (
        debt_observed
        and (tot_debt_local is not None and tot_debt_local <= 0.0)
        and (interest is None or interest <= 0.0)
        and pbildt_local is not None
    ):
        int_cov = 500.0 if pbildt_local >= 0.0 else -50.0
    else:
        int_cov = None

    # Liquidity & Operating Cycle
    curr_ratio = (
        curr_assets / curr_liab
        if curr_assets is not None and curr_liab is not None and curr_liab > 0.0
        else None
    )
    quick_ratio = (
        (curr_assets - max(0.0, inventory or 0.0)) / curr_liab
        if curr_assets is not None and curr_liab is not None and curr_liab > 0.0
        else None
    )

    op_cycle: Optional[float] = None
    if receivables is not None and payables is not None and rev is not None and rev > 0.0:
        dso = 365.0 * receivables / rev
        cost_denom = cogs if (cogs is not None and cogs > 0.0) else rev
        dio = 365.0 * max(0.0, inventory) / cost_denom if inventory is not None else 0.0
        dpo = 365.0 * payables / cost_denom
        op_cycle = dso + dio - dpo

    # YoY Growth (%)
    inc_growth = (
        ((rev - prior_rev) / abs(prior_rev)) * 100.0
        if rev is not None and prior_rev is not None and abs(prior_rev) > 0.0
        else None
    )
    pat_growth = (
        ((ni - prior_ni) / abs(prior_ni)) * 100.0
        if ni is not None and prior_ni is not None and abs(prior_ni) > 0.0
        else None
    )

    # Exact feature-level observation flags across the 19 deterministic base features
    observed_flags = [
        rev_cr is not None,                                  # log_toi
        eq_cr is not None,                                   # signed_log_networth
        tce_cr is not None and debt_observed,                # log_tce
        pbildt_margin is not None,                           # pbildt_margin_clip
        pat_margin is not None,                              # pat_margin_clip
        roce is not None,                                    # roce_clip
        gca_cr is not None and debt_observed,                # gca_to_debt
        pbildt_cr is not None and debt_observed,             # pbildt_to_debt
        eq_cr is not None and tce_cr is not None and debt_observed,  # networth_to_tce
        int_cov is not None,                                 # asinh_interest_coverage
        debt_observed,                                       # short_term_debt_share
        eq_cr is not None,                                   # is_negative_networth
        gca_cr is not None,                                  # is_negative_gca
        pbildt_cr is not None,                               # is_negative_pbildt
        curr_ratio is not None,                              # current_ratio_clip
        quick_ratio is not None,                             # quick_ratio_clip
        op_cycle is not None,                                # op_cycle_clip
        inc_growth is not None,                              # income_growth_clip
        pat_growth is not None,                              # pat_growth_clip
    ]
    coverage_pct = round(sum(observed_flags) / len(observed_flags), 4)

    record = {
        COL_SECTOR: nse_sector,
        COL_MACRO: nse_macro,
        COL_TOI: rev_cr if rev_cr is not None else np.nan,
        COL_NETWORTH: eq_cr if eq_cr is not None else np.nan,
        COL_TCE: tce_cr if tce_cr is not None else np.nan,
        COL_PBILDT: pbildt_cr if pbildt_cr is not None else np.nan,
        COL_GCA: gca_cr if gca_cr is not None else np.nan,
        COL_INTEREST: interest_cr if interest_cr is not None else np.nan,
        COL_PAT: ni_cr if ni_cr is not None else np.nan,
        COL_PBILDT_MARGIN: pbildt_margin if pbildt_margin is not None else np.nan,
        COL_PAT_MARGIN: pat_margin if pat_margin is not None else np.nan,
        COL_ROCE: roce if roce is not None else np.nan,
        COL_INT_COV: int_cov if int_cov is not None else np.nan,
        COL_CURR_RATIO: curr_ratio if curr_ratio is not None else np.nan,
        COL_QUICK_RATIO: quick_ratio if quick_ratio is not None else np.nan,
        COL_OP_CYCLE: op_cycle if op_cycle is not None else np.nan,
        COL_INC_GROWTH: inc_growth if inc_growth is not None else np.nan,
        COL_PAT_GROWTH: pat_growth if pat_growth is not None else np.nan,
        "implied_total_debt": imp_td_cr if imp_td_cr is not None else np.nan,
        "implied_term_debt": imp_term_cr if imp_term_cr is not None else np.nan,
    }
    return pd.DataFrame([record]), coverage_pct


def compute_credit_risk_z(df: pd.DataFrame) -> pd.Series:
    """Compute within-(market, analysis_template) z-score of log(pd_12m), clamped to [-3, 3]."""
    out = pd.Series(np.nan, index=df.index, dtype=float)
    valid_mask = df["pd_12m"].notna() & (df["pd_12m"] > 0.0)
    if not valid_mask.any():
        return out

    log_pd = np.log(df.loc[valid_mask, "pd_12m"].astype(float))
    groups = df.loc[valid_mask].groupby(["market", "analysis_template"], dropna=False)
    for _, grp_idx in groups.groups.items():
        vals = log_pd.loc[grp_idx]
        if len(vals) < 2:
            out.loc[grp_idx] = 0.0
            continue
        std = float(vals.std(ddof=1))
        if not np.isfinite(std) or std <= 1e-12:
            out.loc[grp_idx] = 0.0
            continue
        mean = float(vals.mean())
        z = np.clip((vals - mean) / std, -3.0, 3.0)
        out.loc[grp_idx] = z
    return out


def score_universe(
    fundamentals_df: pd.DataFrame,
    market_daily_df: pd.DataFrame,
    macro_rates: dict[str, float],
    bundle: dict[str, Any],
    published_at: Optional[datetime] = None,
) -> pd.DataFrame:
    """Score the full equity universe with Track 1 (Fundamental) + Track 2 (Merton/KMV)."""
    pub_ts = published_at or datetime.now(timezone.utc)
    usdinr_rate = float(macro_rates["usdinr_rate"])
    rf_us = float(macro_rates["rf_us"])
    rf_in = float(macro_rates["rf_in"])

    # Pre-compute trailing 252-day equity volatility & latest local market cap per security
    vol_by_sec: dict[str, Optional[float]] = {}
    mcap_local_by_sec: dict[str, Optional[float]] = {}
    price_date_by_sec: dict[str, Any] = {}

    if not market_daily_df.empty:
        mkt_sorted = market_daily_df.sort_values(["security_id", "trade_date"])
        for sec_id, grp in mkt_sorted.groupby("security_id", sort=False):
            prices = grp["adj_close"].where(grp["adj_close"].notna(), grp["close_price"])
            vol_by_sec[str(sec_id)] = compute_equity_volatility(prices)

            valid_mcap = grp.dropna(subset=["market_cap_local"])
            if not valid_mcap.empty:
                mcap_local_by_sec[str(sec_id)] = float(valid_mcap.iloc[-1]["market_cap_local"])
            price_date_by_sec[str(sec_id)] = grp.iloc[-1]["trade_date"]

    output_rows: list[dict[str, Any]] = []
    for _, row in fundamentals_df.iterrows():
        sec_id = str(row["security_id"])
        market = str(row["market"]).upper()
        template = str(row["analysis_template"])
        dq_upstream = bool(row.get("dq_passed")) if pd.notna(row.get("dq_passed")) else False
        guarded = is_template_guarded_issuer(market, template)

        # Resolve local market cap (prefer latest fact_market_daily, fallback to USD * FX)
        mcap_local = mcap_local_by_sec.get(sec_id)
        if mcap_local is None:
            mcap_usd = _to_float(row.get("market_cap_usd"))
            if mcap_usd is not None:
                mcap_local = mcap_usd * usdinr_rate if market == "IN" else mcap_usd

        eq_vol = vol_by_sec.get(sec_id)
        rf_rate = rf_us if market == "US" else rf_in

        # Track 1: Fundamental Scorecard
        shadow_notch: Optional[float] = None
        shadow_rating: Optional[str] = None
        p_ig: Optional[float] = None
        pd_12m_fund: Optional[float] = None
        fund_cov: Optional[float] = None

        if not guarded:
            rec_df, fund_cov = build_fundamental_record(row, usdinr_rate=usdinr_rate)
            # Require at least 50% observed feature coverage and non-null scale (revenue & equity)
            has_core_scale = pd.notna(rec_df.iloc[0][COL_TOI]) and pd.notna(
                rec_df.iloc[0][COL_NETWORTH]
            )
            if fund_cov >= MIN_FUNDAMENTAL_COVERAGE and has_core_scale:
                scored = score_company_record(rec_df, bundle)
                shadow_notch = round(float(scored["expected_notch"]), 4)
                shadow_rating = str(scored["shadow_rating"])
                p_ig = round(float(scored["p_ig"]), 6)
                pd_12m_fund = round(map_probs_18_to_pd_12m(scored["probs_18"]), 6)

        # Track 2: Structural Merton/KMV
        std_local, ltd_local, tot_debt_local, _ = _extract_debt_inputs(row)
        merton_res = solve_merton_kmv(
            market_cap_local=mcap_local,
            equity_vol_252d=eq_vol,
            risk_free_rate=rf_rate,
            short_term_debt=std_local,
            long_term_debt=ltd_local,
            total_debt=tot_debt_local,
            total_liabilities=_to_float(row.get("total_liabilities")),
            analysis_template=template,
            dq_passed=dq_upstream,
        )
        pd_12m_merton = (
            round(float(merton_res.pd_12m_merton), 6)
            if merton_res.pd_12m_merton is not None
            else None
        )
        dtd = (
            round(float(merton_res.distance_to_default), 4)
            if merton_res.distance_to_default is not None
            else None
        )

        # Hybrid Blending
        has_fund = pd_12m_fund is not None and (fund_cov is not None and fund_cov >= MIN_FUNDAMENTAL_COVERAGE)
        has_merton = pd_12m_merton is not None

        if not guarded and has_fund and has_merton:
            assert pd_12m_fund is not None and pd_12m_merton is not None
            if market == "IN":
                pd_12m: Optional[float] = round(
                    0.50 * pd_12m_fund + 0.50 * pd_12m_merton, 6
                )
                scoring_method = "HYBRID_50_50"
            else:
                pd_12m = round(0.30 * pd_12m_fund + 0.70 * pd_12m_merton, 6)
                scoring_method = "HYBRID_30_70"
        elif has_merton:
            pd_12m = pd_12m_merton
            scoring_method = "MERTON_ONLY"
        elif not guarded and has_fund:
            pd_12m = pd_12m_fund
            scoring_method = "FUNDAMENTAL_ONLY"
        else:
            pd_12m = None
            scoring_method = "UNSCORED_DQ"

        ecl_1y = round(pd_12m * LGD_BASELINE, 6) if pd_12m is not None else None
        distress_tier = classify_distress_tier(pd_12m)
        row_dq_passed = bool(dq_upstream and pd_12m is not None)

        p_date = row.get("price_date")
        if pd.isna(p_date):
            p_date = price_date_by_sec.get(sec_id)

        output_rows.append(
            {
                "as_of_date": row.get("as_of_date"),
                "price_date": p_date,
                "ttm_period_end_date": row.get("ttm_period_end_date"),
                "security_id": sec_id,
                "ticker": str(row["ticker"]),
                "company_name": str(row["company_name"])
                if pd.notna(row.get("company_name"))
                else str(row["ticker"]),
                "market": market,
                "currency": str(row["currency"]),
                "canonical_sector": str(row["canonical_sector"]),
                "analysis_template": template,
                "scoring_method": scoring_method,
                "is_template_guarded": guarded,
                "pd_12m": pd_12m,
                "pd_12m_fundamental": pd_12m_fund,
                "pd_12m_merton": pd_12m_merton,
                "distance_to_default": dtd,
                "equity_vol_252d": round(float(eq_vol), 6) if eq_vol is not None else None,
                "expected_credit_loss_1y": ecl_1y,
                "distress_tier": distress_tier,
                "credit_risk_z": np.nan,
                "shadow_notch": shadow_notch,
                "shadow_rating": shadow_rating,
                "p_ig": p_ig,
                "fundamental_feature_coverage_pct": fund_cov,
                "merton_status": merton_res.merton_status,
                "dq_passed": row_dq_passed,
                "contract_version": CONTRACT_VERSION,
                "published_at": pub_ts,
            }
        )

    out_df = pd.DataFrame(output_rows)
    out_df["credit_risk_z"] = compute_credit_risk_z(out_df).round(4)

    # Normalize date columns cleanly for Parquet & BigQuery DATE compatibility
    for date_col in ("as_of_date", "price_date", "ttm_period_end_date"):
        out_df[date_col] = pd.to_datetime(out_df[date_col], errors="coerce").dt.date

    return out_df[list(CONTRACT_COLUMNS)]


def fetch_bq_inputs(
    project_id: str = DEFAULT_PROJECT_ID,
    location: str = DEFAULT_BQ_LOCATION,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Read equity fundamentals, daily market history, and macro benchmarks from BigQuery."""
    from google.cloud import bigquery

    client = bigquery.Client(project=project_id, location=location)

    fundamentals_sql = f"""
    SELECT
      m.security_id,
      m.ticker,
      COALESCE(d.company_name, m.company_name, m.ticker) AS company_name,
      m.market,
      m.currency,
      m.canonical_sector,
      COALESCE(d.native_sector, m.native_sector) AS native_sector,
      COALESCE(d.native_macro_sector, m.native_macro_sector) AS native_macro_sector,
      m.analysis_template,
      m.ttm_period_end_date,
      m.revenue,
      m.cogs,
      m.ebit,
      m.da,
      m.interest_expense,
      m.net_income,
      m.cash,
      m.receivables,
      m.inventory,
      m.payables,
      m.current_assets,
      m.current_liabilities,
      m.short_term_debt,
      m.long_term_debt,
      m.total_assets,
      m.total_liabilities,
      m.total_equity_parent,
      m.total_equity_total,
      m.prior_fy_revenue,
      m.prior_fy_net_income,
      f.as_of_date,
      f.price_date,
      f.market_cap_usd,
      f.dq_passed
    FROM `{project_id}.equity_marts.mart_ttm_financials` m
    LEFT JOIN `{project_id}.equity_core.dim_security` d
      ON m.security_id = d.security_id
    LEFT JOIN `{project_id}.signals_equity.v1_fundamental_factors` f
      ON m.security_id = f.security_id
    WHERE COALESCE(d.is_active, TRUE)
    ORDER BY m.market, m.ticker
    """

    market_daily_sql = f"""
    WITH max_dt AS (
      SELECT MAX(trade_date) AS latest_date
      FROM `{project_id}.equity_core.fact_market_daily`
    )
    SELECT
      md.security_id,
      md.trade_date,
      md.close_price,
      md.adj_close,
      md.market_cap_local
    FROM `{project_id}.equity_core.fact_market_daily` md
    CROSS JOIN max_dt
    WHERE md.trade_date >= DATE_SUB(max_dt.latest_date, INTERVAL 400 DAY)
    ORDER BY md.security_id, md.trade_date
    """

    macro_sql = f"""
    SELECT series_id, value
    FROM (
      SELECT
        series_id,
        value,
        ROW_NUMBER() OVER (PARTITION BY series_id ORDER BY obs_date DESC) AS rn
      FROM `{project_id}.equity_core.fact_macro_benchmarks`
      WHERE series_id IN ('USDINR=X', 'DGS10', 'INDIRLTLT01STM')
    )
    WHERE rn = 1
    """

    # Always disable BigQuery Storage API client to keep dependencies lean and consistent
    fundamentals_df = client.query(fundamentals_sql).to_dataframe(
        create_bqstorage_client=False
    )
    market_daily_df = client.query(market_daily_sql).to_dataframe(
        create_bqstorage_client=False
    )
    macro_df = client.query(macro_sql).to_dataframe(create_bqstorage_client=False)

    macro_map = dict(zip(macro_df["series_id"], macro_df["value"].astype(float)))
    if "USDINR=X" not in macro_map:
        raise RuntimeError("Missing required macro benchmark 'USDINR=X' in fact_macro_benchmarks")

    # DGS10 and INDIRLTLT01STM are stored in percent (e.g., 4.85, 7.38) -> convert to decimals
    raw_dgs10 = float(macro_map.get("DGS10", 4.5))
    raw_in10 = float(macro_map.get("INDIRLTLT01STM", 7.0))
    macro_rates = {
        "usdinr_rate": float(macro_map["USDINR=X"]),
        "rf_us": raw_dgs10 / 100.0 if raw_dgs10 > 1.0 else raw_dgs10,
        "rf_in": raw_in10 / 100.0 if raw_in10 > 1.0 else raw_in10,
    }
    return fundamentals_df, market_daily_df, macro_rates


def write_to_bigquery(
    df: pd.DataFrame,
    project_id: str = DEFAULT_PROJECT_ID,
    dataset_id: str = TARGET_DATASET,
    table_id: str = TARGET_TABLE,
    location: str = DEFAULT_BQ_LOCATION,
) -> str:
    """Publish scored signals to BigQuery (`WRITE_TRUNCATE`, clustered by market, security_id)."""
    from google.cloud import bigquery

    client = bigquery.Client(project=project_id, location=location)
    dataset_ref = bigquery.Dataset(f"{project_id}.{dataset_id}")
    dataset_ref.location = location
    client.create_dataset(dataset_ref, exists_ok=True)

    full_table_id = f"{project_id}.{dataset_id}.{table_id}"
    schema = [
        bigquery.SchemaField("as_of_date", "DATE"),
        bigquery.SchemaField("price_date", "DATE"),
        bigquery.SchemaField("ttm_period_end_date", "DATE"),
        bigquery.SchemaField("security_id", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("ticker", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("company_name", "STRING"),
        bigquery.SchemaField("market", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("currency", "STRING"),
        bigquery.SchemaField("canonical_sector", "STRING"),
        bigquery.SchemaField("analysis_template", "STRING"),
        bigquery.SchemaField("scoring_method", "STRING"),
        bigquery.SchemaField("is_template_guarded", "BOOL"),
        bigquery.SchemaField("pd_12m", "FLOAT64"),
        bigquery.SchemaField("pd_12m_fundamental", "FLOAT64"),
        bigquery.SchemaField("pd_12m_merton", "FLOAT64"),
        bigquery.SchemaField("distance_to_default", "FLOAT64"),
        bigquery.SchemaField("equity_vol_252d", "FLOAT64"),
        bigquery.SchemaField("expected_credit_loss_1y", "FLOAT64"),
        bigquery.SchemaField("distress_tier", "STRING"),
        bigquery.SchemaField("credit_risk_z", "FLOAT64"),
        bigquery.SchemaField("shadow_notch", "FLOAT64"),
        bigquery.SchemaField("shadow_rating", "STRING"),
        bigquery.SchemaField("p_ig", "FLOAT64"),
        bigquery.SchemaField("fundamental_feature_coverage_pct", "FLOAT64"),
        bigquery.SchemaField("merton_status", "STRING"),
        bigquery.SchemaField("dq_passed", "BOOL"),
        bigquery.SchemaField("contract_version", "STRING"),
        bigquery.SchemaField("published_at", "TIMESTAMP"),
    ]
    job_config = bigquery.LoadJobConfig(
        schema=schema,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
        clustering_fields=["market", "security_id"],
    )
    job = client.load_table_from_dataframe(df, full_table_id, job_config=job_config)
    job.result()
    return full_table_id


def run_publisher(
    project_id: str = DEFAULT_PROJECT_ID,
    location: str = DEFAULT_BQ_LOCATION,
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    dry_run: bool = False,
    dry_run_output: Path = DEFAULT_DRY_RUN_PATH,
) -> pd.DataFrame:
    """End-to-end batch publisher entrypoint (supports --dry-run local parquet preview)."""
    bundle = joblib.load(bundle_path)
    fundamentals_df, market_daily_df, macro_rates = fetch_bq_inputs(
        project_id=project_id, location=location
    )
    scored_df = score_universe(
        fundamentals_df=fundamentals_df,
        market_daily_df=market_daily_df,
        macro_rates=macro_rates,
        bundle=bundle,
    )

    if dry_run:
        dry_run_output.parent.mkdir(parents=True, exist_ok=True)
        scored_df.to_parquet(dry_run_output, index=False)
    else:
        write_to_bigquery(
            scored_df,
            project_id=project_id,
            dataset_id=TARGET_DATASET,
            table_id=TARGET_TABLE,
            location=location,
        )
    return scored_df
