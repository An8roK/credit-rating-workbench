"""Currency-invariant Merton/KMV structural default-risk engine.

Computes 1-year Distance-to-Default (DtD) and structural Probability of Default
(`pd_12m_merton`) from equity market value, annualized 252-day equity volatility,
local risk-free rate, and template-aware default point without currency distortion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
from scipy.stats import t as student_t

DTD_MIN = -5.0
DTD_MAX = 10.0
PD_MIN = 0.0001
PD_MAX = 0.9999
EDF_STUDENT_T_DF = 5
DEFAULT_HORIZON_YEARS = 1.0
ANNUALIZATION_DAYS = 252
MIN_TRADING_DAYS_VOL = 60

TEMPLATE_CORPORATE = "CORPORATE_NON_FIN"
TEMPLATE_FINANCIAL = "FINANCIAL_INSTITUTIONS"
TEMPLATE_REIT = "REAL_ESTATE_REIT"


@dataclass(frozen=True)
class MertonResult:
    """Structured output of the Merton/KMV solver for a single issuer."""

    distance_to_default: Optional[float]
    pd_12m_merton: Optional[float]
    asset_value: Optional[float]
    asset_vol: Optional[float]
    default_point: Optional[float]
    merton_status: str


def _clean_positive_or_zero(value: Optional[float]) -> Optional[float]:
    """Return finite float or None; preserves 0.0 while rejecting NaN/inf."""
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(v):
        return None
    return max(0.0, v)


def compute_equity_volatility(
    prices: pd.Series | np.ndarray,
    window: int = ANNUALIZATION_DAYS,
    min_obs: int = MIN_TRADING_DAYS_VOL,
) -> Optional[float]:
    """Compute annualized log-return equity volatility over trailing trading days.

    Requires at least `min_obs` valid log returns (60 trading days by default) and
    uses the trailing `window` (252) returns when longer history is available.
    """
    arr = np.asarray(prices, dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    if arr.size < min_obs + 1:
        return None

    log_rets = np.diff(np.log(arr))
    if log_rets.size > window:
        log_rets = log_rets[-window:]
    if log_rets.size < min_obs:
        return None

    vol = float(np.std(log_rets, ddof=1) * np.sqrt(ANNUALIZATION_DAYS))
    if not np.isfinite(vol) or vol <= 0.0:
        return None
    return vol


def compute_default_point(
    short_term_debt: Optional[float],
    long_term_debt: Optional[float],
    total_debt: Optional[float],
    total_liabilities: Optional[float],
    analysis_template: str,
) -> tuple[Optional[float], str]:
    """Derive template-aware 1-year KMV default point D in local currency.

    Rules:
    - CORPORATE_NON_FIN & REAL_ESTATE_REIT: D = STD + 0.5 * LTD when either split
      component is populated, falling back to 0.75 * total_debt when only total_debt
      is supplied.
    - FINANCIAL_INSTITUTIONS: D = STD + 0.5 * LTD when populated, falling back to
      0.5 * total_debt; never substitutes raw customer deposits (`total_liabilities`)
      without explicit debt reporting.
    """
    # `total_liabilities` is accepted for interface completeness and intentionally
    # not substituted for corporate debt on financial institutions.
    _ = total_liabilities

    std = _clean_positive_or_zero(short_term_debt)
    ltd = _clean_positive_or_zero(long_term_debt)
    tot = _clean_positive_or_zero(total_debt)

    if std is not None or ltd is not None:
        d_val = (std if std is not None else 0.0) + 0.5 * (
            ltd if ltd is not None else 0.0
        )
        return float(d_val), "STD_PLUS_HALF_LTD"

    if tot is not None:
        if analysis_template == TEMPLATE_FINANCIAL:
            return float(0.5 * tot), "FINANCIAL_HALF_TOTAL_DEBT"
        return float(0.75 * tot), "FALLBACK_075_TOTAL_DEBT"

    return None, "DEBT_UNAVAILABLE"


def _bsm_equity_and_d1(
    asset_value: float,
    asset_vol: float,
    default_point: float,
    risk_free_rate: float,
    horizon_years: float,
) -> tuple[float, float, float]:
    """Return (equity_model, d1, d2) under Black-Scholes-Merton."""
    sqrt_t = np.sqrt(horizon_years)
    vol_sqrt_t = asset_vol * sqrt_t
    d1 = (
        np.log(asset_value / default_point)
        + (risk_free_rate + 0.5 * asset_vol * asset_vol) * horizon_years
    ) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    pv_d = default_point * np.exp(-risk_free_rate * horizon_years)
    equity_val = asset_value * norm.cdf(d1) - pv_d * norm.cdf(d2)
    return float(equity_val), float(d1), float(d2)


def _solve_asset_value_given_vol(
    equity_value: float,
    asset_vol: float,
    default_point: float,
    risk_free_rate: float,
    horizon_years: float,
) -> Optional[float]:
    """Solve V_A * N(d1) - D * exp(-rT) * N(d2) = E for V_A > 0 (strictly monotonic)."""
    pv_d = default_point * np.exp(-risk_free_rate * horizon_years)

    def _residual(v_a: float) -> float:
        eq, _, _ = _bsm_equity_and_d1(
            v_a, asset_vol, default_point, risk_free_rate, horizon_years
        )
        return eq - equity_value

    # Because d(E)/d(V_A) = N(d1) in (0, 1], E(V_A) is strictly increasing and
    # satisfies V_A - pv_d <= E(V_A) <= V_A, so the unique root lies in [E, E + pv_d].
    lo = max(equity_value * 0.999999, 1e-12)
    hi = equity_value + pv_d * 1.000001

    f_lo = _residual(lo)
    f_hi = _residual(hi)
    if f_lo == 0.0:
        return lo
    if f_hi == 0.0:
        return hi
    if f_lo > 0.0 or f_hi < 0.0:
        # Widen bracket defensively for extreme vol/rate edge cases
        lo = equity_value * 1e-6
        hi = (equity_value + pv_d) * 2.0
        if _residual(lo) * _residual(hi) > 0.0:
            return None

    try:
        return float(brentq(_residual, lo, hi, xtol=1e-12, rtol=1e-10, maxiter=100))
    except ValueError:
        return None


def dtd_to_edf(raw_dtd: float, df: int = EDF_STUDENT_T_DF) -> float:
    """Map Distance-to-Default to 1-year Expected Default Frequency via Student-t (df=5).

    Gaussian tails compress all investment-grade issuers with DtD >= 3.72 to the 1 bps
    floor. Heavy-tailed Student-t (df=5) aligns structural DtD with empirical KMV/S&P
    1-year default rates across DtD 2..10 (e.g. DtD=2 -> ~5.1%, DtD=3 -> ~1.5%,
    DtD=4 -> ~0.52%, DtD=8 -> ~0.025%).
    """
    dtd = float(np.clip(raw_dtd, DTD_MIN, DTD_MAX))
    return float(np.clip(student_t.cdf(-dtd, df=df), PD_MIN, PD_MAX))


def _clamp_dtd_and_pd(raw_dtd: float) -> tuple[float, float]:
    """Clamp DtD to [-5, 10] and map to Student-t (df=5) structural PD in [1 bps, 99.99%]."""
    dtd = float(np.clip(raw_dtd, DTD_MIN, DTD_MAX))
    pd_val = dtd_to_edf(dtd)
    return dtd, pd_val


def solve_merton_kmv(
    market_cap_local: Optional[float],
    equity_vol_252d: Optional[float],
    risk_free_rate: Optional[float],
    short_term_debt: Optional[float],
    long_term_debt: Optional[float],
    total_debt: Optional[float] = None,
    total_liabilities: Optional[float] = None,
    analysis_template: str = TEMPLATE_CORPORATE,
    dq_passed: bool = True,
    horizon_years: float = DEFAULT_HORIZON_YEARS,
    max_iter: int = 100,
    tol: float = 1e-7,
) -> MertonResult:
    """Compute currency-invariant Merton/KMV Distance-to-Default and 12m PD.

    Uses iterative fixed-point solving initialized from Bharath-Shumway (2008)
    naive estimates, with automatic fallback to Bharath-Shumway naive DtD if the
    coupled system fails to converge.
    """
    d_point, d_status = compute_default_point(
        short_term_debt=short_term_debt,
        long_term_debt=long_term_debt,
        total_debt=total_debt,
        total_liabilities=total_liabilities,
        analysis_template=analysis_template,
    )
    if d_point is None:
        return MertonResult(
            distance_to_default=None,
            pd_12m_merton=None,
            asset_value=None,
            asset_vol=None,
            default_point=None,
            merton_status=d_status,
        )

    # Zero-debt / net-cash guard: cap DtD at 10.0 and floor PD at 1 bps when DQ passes
    if d_point <= 0.0:
        if dq_passed:
            return MertonResult(
                distance_to_default=DTD_MAX,
                pd_12m_merton=PD_MIN,
                asset_value=_clean_positive_or_zero(market_cap_local),
                asset_vol=equity_vol_252d
                if equity_vol_252d is not None and np.isfinite(equity_vol_252d)
                else None,
                default_point=0.0,
                merton_status="ZERO_DEBT_FLOOR",
            )
        return MertonResult(
            distance_to_default=None,
            pd_12m_merton=None,
            asset_value=None,
            asset_vol=None,
            default_point=0.0,
            merton_status="DQ_FAILED_ZERO_DEBT",
        )

    e_val = _clean_positive_or_zero(market_cap_local)
    if e_val is None or e_val <= 0.0:
        return MertonResult(
            distance_to_default=None,
            pd_12m_merton=None,
            asset_value=None,
            asset_vol=None,
            default_point=d_point,
            merton_status="MISSING_MARKET_CAP",
        )

    if (
        equity_vol_252d is None
        or not np.isfinite(equity_vol_252d)
        or equity_vol_252d <= 0.0
    ):
        return MertonResult(
            distance_to_default=None,
            pd_12m_merton=None,
            asset_value=None,
            asset_vol=None,
            default_point=d_point,
            merton_status="INSUFFICIENT_VOL_HISTORY",
        )

    sigma_e = float(equity_vol_252d)
    r = (
        float(risk_free_rate)
        if risk_free_rate is not None and np.isfinite(risk_free_rate)
        else 0.04
    )

    # Scale both E and D by (E + D) internally so Brent's method & tolerances are
    # strictly currency-invariant regardless of whether inputs are in USD or INR.
    scale = e_val + d_point
    e_norm = e_val / scale
    d_norm = d_point / scale

    # Bharath-Shumway (2008) naive initialization
    v_naive = e_norm + d_norm  # identically 1.0
    sigma_d_naive = 0.05 + 0.25 * sigma_e
    sigma_a_naive = float(
        np.clip(
            (e_norm / v_naive) * sigma_e + (d_norm / v_naive) * sigma_d_naive,
            1e-4,
            5.0,
        )
    )
    naive_dtd = (
        np.log(v_naive / d_norm)
        + (r - 0.5 * sigma_a_naive * sigma_a_naive) * horizon_years
    ) / (sigma_a_naive * np.sqrt(horizon_years))

    # Iterative KMV fixed-point solve for (V_A, sigma_A)
    v_curr = v_naive
    sigma_curr = sigma_a_naive
    converged = False

    for _ in range(max_iter):
        v_next = _solve_asset_value_given_vol(
            equity_value=e_norm,
            asset_vol=sigma_curr,
            default_point=d_norm,
            risk_free_rate=r,
            horizon_years=horizon_years,
        )
        if v_next is None or not np.isfinite(v_next) or v_next <= 0.0:
            break

        _, d1, _ = _bsm_equity_and_d1(
            v_next, sigma_curr, d_norm, r, horizon_years
        )
        nd1 = float(norm.cdf(d1))
        if nd1 < 1e-8:
            break

        sigma_target = sigma_e * e_norm / (v_next * nd1)
        if not np.isfinite(sigma_target) or sigma_target <= 0.0:
            break

        # Mild damping stabilizes deep-distress fixed-point updates without changing the root
        sigma_next = float(np.clip(0.5 * sigma_curr + 0.5 * sigma_target, 1e-5, 5.0))
        rel_v = abs(v_next - v_curr) / max(v_curr, 1e-12)
        abs_s = abs(sigma_next - sigma_curr)
        v_curr = v_next
        sigma_curr = sigma_next

        if rel_v < tol and abs_s < tol:
            eq_check, d1_check, _ = _bsm_equity_and_d1(
                v_curr, sigma_curr, d_norm, r, horizon_years
            )
            sigma_e_check = (norm.cdf(d1_check) * v_curr * sigma_curr) / e_norm
            if (
                abs(eq_check - e_norm) / e_norm < 1e-4
                and abs(sigma_e_check - sigma_e) / sigma_e < 1e-3
            ):
                converged = True
                break

    if converged:
        raw_dtd = (
            np.log(v_curr / d_norm)
            + (r - 0.5 * sigma_curr * sigma_curr) * horizon_years
        ) / (sigma_curr * np.sqrt(horizon_years))
        dtd, pd_merton = _clamp_dtd_and_pd(raw_dtd)
        return MertonResult(
            distance_to_default=dtd,
            pd_12m_merton=pd_merton,
            asset_value=float(v_curr * scale),
            asset_vol=float(sigma_curr),
            default_point=d_point,
            merton_status="CONVERGED",
        )

    dtd, pd_merton = _clamp_dtd_and_pd(naive_dtd)
    return MertonResult(
        distance_to_default=dtd,
        pd_12m_merton=pd_merton,
        asset_value=float(v_naive * scale),
        asset_vol=float(sigma_a_naive),
        default_point=d_point,
        merton_status="NAIVE_FALLBACK",
    )
