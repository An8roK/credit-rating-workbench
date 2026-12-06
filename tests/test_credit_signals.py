"""Unit tests for Merton/KMV structural engine and credit-signals batch publisher."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.merton import (
    DTD_MAX,
    EDF_STUDENT_T_DF,
    PD_MAX,
    PD_MIN,
    TEMPLATE_CORPORATE,
    TEMPLATE_FINANCIAL,
    TEMPLATE_REIT,
    compute_default_point,
    compute_equity_volatility,
    dtd_to_edf,
    solve_merton_kmv,
)
from src.signals_publisher import (
    CONTRACT_COLUMNS,
    DEFAULT_BUNDLE_PATH,
    NOTCH_PD_1Y_ARRAY,
    NOTCH_PD_1Y_MAP,
    build_fundamental_record,
    classify_distress_tier,
    is_template_guarded_issuer,
    map_probs_18_to_pd_12m,
    score_universe,
)


# ---------------------------------------------------------------------------
# 1. Merton/KMV Structural Model Tests
# ---------------------------------------------------------------------------
class TestMertonKMV:
    def test_monotonicity_in_leverage(self) -> None:
        """Higher debt (holding equity & vol fixed) strictly lowers DtD and raises PD."""
        debt_levels = [100.0, 160.0, 240.0, 360.0, 550.0]
        results = [
            solve_merton_kmv(
                market_cap_local=100.0,
                equity_vol_252d=0.60,
                risk_free_rate=0.045,
                short_term_debt=0.4 * d,
                long_term_debt=0.6 * d,
                analysis_template=TEMPLATE_CORPORATE,
            )
            for d in debt_levels
        ]
        dtds = [r.distance_to_default for r in results]
        pds = [r.pd_12m_merton for r in results]

        assert all(r.merton_status == "CONVERGED" for r in results)
        assert all(a > b for a, b in zip(dtds, dtds[1:])), f"Non-monotonic DtD: {dtds}"
        assert all(a < b for a, b in zip(pds, pds[1:])), f"Non-monotonic PD: {pds}"

    def test_monotonicity_in_equity_volatility(self) -> None:
        """Higher equity vol (holding equity & debt fixed) strictly lowers DtD and raises PD."""
        vols = [0.40, 0.50, 0.65, 0.80, 1.00]
        results = [
            solve_merton_kmv(
                market_cap_local=100.0,
                equity_vol_252d=v,
                risk_free_rate=0.045,
                short_term_debt=60.0,
                long_term_debt=120.0,
                analysis_template=TEMPLATE_CORPORATE,
            )
            for v in vols
        ]
        dtds = [r.distance_to_default for r in results]
        pds = [r.pd_12m_merton for r in results]

        assert all(r.merton_status == "CONVERGED" for r in results)
        assert all(a > b for a, b in zip(dtds, dtds[1:])), f"Non-monotonic DtD: {dtds}"
        assert all(a < b for a, b in zip(pds, pds[1:])), f"Non-monotonic PD: {pds}"

    def test_currency_invariance_92x(self) -> None:
        """Scaling E and D by 92x (USD -> INR) yields identical DtD and PD."""
        res_usd = solve_merton_kmv(
            market_cap_local=50e9,
            equity_vol_252d=0.32,
            risk_free_rate=0.05,
            short_term_debt=8e9,
            long_term_debt=24e9,
            analysis_template=TEMPLATE_CORPORATE,
        )
        fx = 92.0
        res_inr = solve_merton_kmv(
            market_cap_local=50e9 * fx,
            equity_vol_252d=0.32,
            risk_free_rate=0.05,
            short_term_debt=8e9 * fx,
            long_term_debt=24e9 * fx,
            analysis_template=TEMPLATE_CORPORATE,
        )
        assert res_usd.merton_status == "CONVERGED"
        assert res_inr.merton_status == "CONVERGED"
        assert res_usd.distance_to_default == pytest.approx(
            res_inr.distance_to_default, abs=1e-9
        )
        assert res_usd.pd_12m_merton == pytest.approx(
            res_inr.pd_12m_merton, abs=1e-12
        )

    def test_zero_debt_floor_and_dq_guard(self) -> None:
        """Zero debt with dq_passed=True hits DtD=10.0, PD=1 bps floor; dq_passed=False flags."""
        res_ok = solve_merton_kmv(
            market_cap_local=10e9,
            equity_vol_252d=0.28,
            risk_free_rate=0.045,
            short_term_debt=0.0,
            long_term_debt=0.0,
            dq_passed=True,
        )
        assert res_ok.merton_status == "ZERO_DEBT_FLOOR"
        assert res_ok.distance_to_default == DTD_MAX
        assert res_ok.pd_12m_merton == PD_MIN

        res_bad_dq = solve_merton_kmv(
            market_cap_local=10e9,
            equity_vol_252d=0.28,
            risk_free_rate=0.045,
            short_term_debt=0.0,
            long_term_debt=0.0,
            dq_passed=False,
        )
        assert res_bad_dq.merton_status == "DQ_FAILED_ZERO_DEBT"
        assert res_bad_dq.distance_to_default is None
        assert res_bad_dq.pd_12m_merton is None

    def test_financial_institution_deposit_guard(self) -> None:
        """Banks never substitute raw total_liabilities (deposits) when debt is missing."""
        d_missing, status_missing = compute_default_point(
            short_term_debt=None,
            long_term_debt=None,
            total_debt=None,
            total_liabilities=2.0e12,
            analysis_template=TEMPLATE_FINANCIAL,
        )
        assert d_missing is None
        assert status_missing == "DEBT_UNAVAILABLE"

        d_fallback, status_fallback = compute_default_point(
            short_term_debt=None,
            long_term_debt=None,
            total_debt=100.0,
            total_liabilities=2000.0,
            analysis_template=TEMPLATE_FINANCIAL,
        )
        assert d_fallback == pytest.approx(50.0)
        assert status_fallback == "FINANCIAL_HALF_TOTAL_DEBT"

    def test_student_t_edf_calibration_points(self) -> None:
        """Student-t (df=5) EDF matches empirical KMV/S&P 1Y calibration across DtD 2..8."""
        assert EDF_STUDENT_T_DF == 5
        assert dtd_to_edf(2.0) == pytest.approx(0.0510, abs=0.0015)
        assert dtd_to_edf(3.0) == pytest.approx(0.0150, abs=0.0010)
        assert dtd_to_edf(4.0) == pytest.approx(0.0052, abs=0.0005)
        assert dtd_to_edf(8.0) == pytest.approx(0.00025, abs=0.00003)
        # Strictly decreasing across DtD 2 -> 8 and bounded within [PD_MIN, PD_MAX]
        curve = [dtd_to_edf(x) for x in (2.0, 3.0, 4.0, 6.0, 8.0, 10.0)]
        assert all(a > b for a, b in zip(curve, curve[1:]))
        assert all(PD_MIN <= v <= PD_MAX for v in curve)

    def test_equity_volatility_min_obs(self) -> None:
        rng = np.random.default_rng(42)
        short_prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=50)))
        assert compute_equity_volatility(short_prices, min_obs=60) is None

        long_prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=260)))
        vol = compute_equity_volatility(long_prices, min_obs=60)
        assert vol is not None
        assert 0.10 < vol < 0.50


# ---------------------------------------------------------------------------
# 2. Monotonic 18-Notch S&P PD Lookup Table Tests
# ---------------------------------------------------------------------------
class TestNotchPDCurve:
    def test_strictly_monotonic_and_exact_anchors(self) -> None:
        assert len(NOTCH_PD_1Y_ARRAY) == 18
        assert np.all(np.diff(NOTCH_PD_1Y_ARRAY) > 0.0)
        assert NOTCH_PD_1Y_MAP["AAA"] == pytest.approx(0.0001)
        assert NOTCH_PD_1Y_MAP["AA"] == pytest.approx(0.0002)
        assert NOTCH_PD_1Y_MAP["A"] == pytest.approx(0.0005)
        assert NOTCH_PD_1Y_MAP["BBB"] == pytest.approx(0.0014)
        assert NOTCH_PD_1Y_MAP["BB"] == pytest.approx(0.0056)
        assert NOTCH_PD_1Y_MAP["B"] == pytest.approx(0.0293)
        assert NOTCH_PD_1Y_MAP["C"] == pytest.approx(0.2612)
        assert NOTCH_PD_1Y_MAP["D"] == pytest.approx(1.0000)

    def test_bounded_pd_outputs(self) -> None:
        p_aaa = np.zeros(18)
        p_aaa[0] = 1.0
        assert map_probs_18_to_pd_12m(p_aaa) == pytest.approx(PD_MIN)

        p_d = np.zeros(18)
        p_d[-1] = 1.0
        assert map_probs_18_to_pd_12m(p_d) == pytest.approx(PD_MAX)

        p_uniform = np.full(18, 1.0 / 18.0)
        pd_u = map_probs_18_to_pd_12m(p_uniform)
        assert PD_MIN <= pd_u <= PD_MAX


# ---------------------------------------------------------------------------
# 3. Template Guards & End-to-End Batch Scorer Tests
# ---------------------------------------------------------------------------
def _make_synthetic_prices(sec_ids: list[str], seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-11-01", periods=260)
    frames = []
    for i, sec_id in enumerate(sec_ids):
        vol = 0.015 + 0.002 * i
        prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0, vol, size=len(dates))))
        mcap = 50e9 if sec_id.startswith("US_") else 5e11
        frames.append(
            pd.DataFrame(
                {
                    "security_id": sec_id,
                    "trade_date": dates.date,
                    "close_price": prices,
                    "adj_close": prices,
                    "market_cap_local": mcap,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


class TestTemplateGuardsAndBatchScorer:
    def test_template_guard_predicate(self) -> None:
        assert is_template_guarded_issuer("US", TEMPLATE_FINANCIAL) is True
        assert is_template_guarded_issuer("IN", TEMPLATE_FINANCIAL) is True
        assert is_template_guarded_issuer("US", TEMPLATE_REIT) is True
        assert is_template_guarded_issuer("IN", TEMPLATE_REIT) is False
        assert is_template_guarded_issuer("US", TEMPLATE_CORPORATE) is False
        assert is_template_guarded_issuer("IN", TEMPLATE_CORPORATE) is False

    def test_missing_debt_not_zero_imputed_when_interest_positive(self) -> None:
        row = pd.Series(
            {
                "market": "US",
                "analysis_template": TEMPLATE_CORPORATE,
                "canonical_sector": "Energy",
                "native_sector": "Energy",
                "native_macro_sector": "Energy",
                "revenue": 3.0e9,
                "cogs": 1.8e9,
                "ebit": 5.0e8,
                "da": 3.0e8,
                "interest_expense": 1.5e8,
                "net_income": 2.5e8,
                "total_equity_total": 4.0e9,
                "short_term_debt": np.nan,
                "long_term_debt": np.nan,
                "current_assets": 8.0e8,
                "current_liabilities": 6.0e8,
                "receivables": 3.0e8,
                "inventory": 1.0e8,
                "payables": 2.5e8,
                "prior_fy_revenue": 2.8e9,
                "prior_fy_net_income": 2.2e8,
            }
        )
        rec_df, cov = build_fundamental_record(row, usdinr_rate=92.0)
        assert pd.isna(rec_df.iloc[0]["implied_total_debt"])
        assert cov < 0.80  # 5 debt-dependent features marked unobserved

    def test_distress_tier_boundaries(self) -> None:
        assert classify_distress_tier(0.0001) == "LOW"
        assert classify_distress_tier(0.0049) == "LOW"
        assert classify_distress_tier(0.0050) == "WATCH"
        assert classify_distress_tier(0.0199) == "WATCH"
        assert classify_distress_tier(0.0200) == "ELEVATED"
        assert classify_distress_tier(0.0499) == "ELEVATED"
        assert classify_distress_tier(0.0500) == "DISTRESSED"
        assert classify_distress_tier(None) is None

    def test_score_universe_guards_and_contract(self) -> None:
        bundle_path = Path(DEFAULT_BUNDLE_PATH)
        assert bundle_path.exists(), f"Missing frozen model bundle at {bundle_path}"
        bundle = joblib.load(bundle_path)

        base_fin = {
            "as_of_date": date(2026, 11, 30),
            "price_date": date(2026, 11, 30),
            "ttm_period_end_date": date(2026, 9, 30),
            "revenue": 20e9,
            "cogs": 11e9,
            "ebit": 4e9,
            "da": 1e9,
            "interest_expense": 0.4e9,
            "net_income": 2.8e9,
            "cash": 5e9,
            "receivables": 2e9,
            "inventory": 1e9,
            "payables": 1.5e9,
            "current_assets": 9e9,
            "current_liabilities": 5e9,
            "short_term_debt": 2e9,
            "long_term_debt": 8e9,
            "total_assets": 40e9,
            "total_liabilities": 20e9,
            "total_equity_parent": 20e9,
            "total_equity_total": 20e9,
            "prior_fy_revenue": 18e9,
            "prior_fy_net_income": 2.5e9,
            "market_cap_usd": 50e9,
            "dq_passed": True,
        }
        rows = [
            {
                **base_fin,
                "security_id": "US_CORP",
                "ticker": "USCORP",
                "company_name": "US Corp",
                "market": "US",
                "currency": "USD",
                "canonical_sector": "Industrials",
                "native_sector": "Industrials",
                "native_macro_sector": "Industrials",
                "analysis_template": TEMPLATE_CORPORATE,
            },
            {
                **base_fin,
                "security_id": "IN_CORP",
                "ticker": "INCORP.NS",
                "company_name": "IN Corp",
                "market": "IN",
                "currency": "INR",
                "canonical_sector": "Industrials",
                "native_sector": "Capital Goods",
                "native_macro_sector": "Industrials",
                "analysis_template": TEMPLATE_CORPORATE,
                "revenue": 2e11,
                "total_equity_total": 1.5e11,
                "short_term_debt": 1e10,
                "long_term_debt": 4e10,
            },
            {
                **base_fin,
                "security_id": "US_BANK",
                "ticker": "JPM",
                "company_name": "JPMorgan Chase",
                "market": "US",
                "currency": "USD",
                "canonical_sector": "Financials",
                "native_sector": "Financials",
                "native_macro_sector": "Financials",
                "analysis_template": TEMPLATE_FINANCIAL,
            },
            {
                **base_fin,
                "security_id": "IN_BANK",
                "ticker": "HDFCBANK.NS",
                "company_name": "HDFC Bank",
                "market": "IN",
                "currency": "INR",
                "canonical_sector": "Financials",
                "native_sector": "Financial Services",
                "native_macro_sector": "Financial Services",
                "analysis_template": TEMPLATE_FINANCIAL,
            },
            {
                **base_fin,
                "security_id": "US_REIT",
                "ticker": "PLD",
                "company_name": "Prologis",
                "market": "US",
                "currency": "USD",
                "canonical_sector": "Real Estate",
                "native_sector": "Real Estate",
                "native_macro_sector": "Real Estate",
                "analysis_template": TEMPLATE_REIT,
            },
            {
                **base_fin,
                "security_id": "IN_REIT",
                "ticker": "GODREJPROP.NS",
                "company_name": "Godrej Properties",
                "market": "IN",
                "currency": "INR",
                "canonical_sector": "Real Estate",
                "native_sector": "Realty",
                "native_macro_sector": "Consumer Discretionary",
                "analysis_template": TEMPLATE_REIT,
                "revenue": 6e10,
                "total_equity_total": 1.2e11,
                "short_term_debt": 1e10,
                "long_term_debt": 5e10,
            },
        ]
        fund_df = pd.DataFrame(rows)
        mkt_df = _make_synthetic_prices([r["security_id"] for r in rows])
        macro = {"usdinr_rate": 92.29, "rf_us": 0.0485, "rf_in": 0.0738}

        out = score_universe(fund_df, mkt_df, macro, bundle)
        assert list(out.columns) == list(CONTRACT_COLUMNS)
        assert len(out) == 6

        by_id = out.set_index("security_id")
        # Guarded templates must have is_template_guarded=True and NULL fundamental outputs
        for guarded_id in ("US_BANK", "IN_BANK", "US_REIT"):
            r = by_id.loc[guarded_id]
            assert bool(r["is_template_guarded"]) is True
            assert pd.isna(r["shadow_notch"])
            assert pd.isna(r["shadow_rating"])
            assert pd.isna(r["p_ig"])
            assert pd.isna(r["pd_12m_fundamental"])
            assert r["scoring_method"] == "MERTON_ONLY"
            assert r["pd_12m"] == pytest.approx(r["pd_12m_merton"])

        # Unguarded US corporate -> HYBRID_30_70
        us_c = by_id.loc["US_CORP"]
        assert bool(us_c["is_template_guarded"]) is False
        assert us_c["scoring_method"] == "HYBRID_30_70"
        assert pd.notna(us_c["shadow_notch"])
        assert us_c["pd_12m"] == pytest.approx(
            0.30 * us_c["pd_12m_fundamental"] + 0.70 * us_c["pd_12m_merton"], abs=1e-5
        )

        # Unguarded IN corporate & IN REIT -> HYBRID_50_50
        for in_id in ("IN_CORP", "IN_REIT"):
            r = by_id.loc[in_id]
            assert bool(r["is_template_guarded"]) is False
            assert r["scoring_method"] == "HYBRID_50_50"
            assert pd.notna(r["shadow_notch"])
            assert r["pd_12m"] == pytest.approx(
                0.50 * r["pd_12m_fundamental"] + 0.50 * r["pd_12m_merton"], abs=1e-5
            )

        # ECL = 0.60 * pd_12m and bounded z-scores
        assert np.allclose(
            out["expected_credit_loss_1y"].to_numpy(),
            out["pd_12m"].to_numpy() * 0.60,
            atol=1e-5,
        )
        assert (out["credit_risk_z"].abs() <= 3.0).all()
