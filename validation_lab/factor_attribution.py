"""Linear factor attribution with heteroskedasticity and autocorrelation robust errors."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

# Below this many aligned observations the regression (and its HAC covariance)
# is too noisy to report; attribution is skipped instead.
MIN_OBS = 60


def _newey_west_cov(design: np.ndarray, resid: np.ndarray, lags: int) -> np.ndarray:
    """HAC sandwich covariance of OLS coefficients (Newey-West, Bartlett kernel)."""
    xtx_inv = np.linalg.pinv(design.T @ design)
    weighted = design * resid[:, None]
    meat = weighted.T @ weighted
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1)
        gamma = weighted[lag:].T @ weighted[:-lag]
        meat = meat + weight * (gamma + gamma.T)
    return np.asarray(xtx_inv @ meat @ xtx_inv, dtype=float)


def factor_attribution(
    strategy_returns: pd.Series,
    factor_returns: pd.DataFrame,
    *,
    rf_period: float = 0.0,
    periods_per_year: int = 252,
    hac_lags: int | None = None,
) -> dict[str, Any]:
    """Regress strategy excess returns on the factor panel.

    Returns per-factor betas with Newey-West t-stats, annualized alpha (the
    intercept) with its t-stat, R-squared, and the appraisal ratio (annualized
    alpha over residual vol). A ``status`` field reports ``ok`` or a
    ``skipped: <reason>`` string when there is not enough aligned data.
    """
    if factor_returns is None or factor_returns.empty:
        return {"status": "skipped: no factor proxies available", "n_obs": 0}

    paired = pd.concat(
        [strategy_returns.rename("strategy"), factor_returns], axis=1, sort=True
    ).dropna()
    factor_names = list(factor_returns.columns)
    n_obs = int(len(paired))
    if n_obs < MIN_OBS:
        return {
            "status": f"skipped: only {n_obs} aligned observations (< {MIN_OBS})",
            "n_obs": n_obs,
        }

    y = paired["strategy"].to_numpy(dtype=float) - rf_period
    factor_matrix = paired[factor_names].to_numpy(dtype=float)
    design = np.column_stack([np.ones(n_obs), factor_matrix])

    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    cov = _newey_west_cov(
        design,
        resid,
        hac_lags if hac_lags is not None else _default_hac_lags(n_obs),
    )
    std_err = np.sqrt(np.clip(np.diag(cov), 0.0, None))

    def _tstat(idx: int) -> float:
        return float(coef[idx] / std_err[idx]) if std_err[idx] > 0 else 0.0

    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    resid_vol_annual = float(np.std(resid, ddof=1) * math.sqrt(periods_per_year))
    alpha_annual = float(coef[0] * periods_per_year)
    appraisal = alpha_annual / resid_vol_annual if resid_vol_annual > 0 else 0.0

    factors = {
        name: {"beta": float(coef[i + 1]), "tstat": _tstat(i + 1)}
        for i, name in enumerate(factor_names)
    }
    dominant = (
        max(factors, key=lambda k: abs(factors[k]["beta"])) if factors else None
    )

    return {
        "status": "ok",
        "n_obs": n_obs,
        "alpha_annual": alpha_annual,
        "alpha_tstat": _tstat(0),
        "r_squared": float(r_squared),
        "appraisal_ratio": float(appraisal),
        "residual_vol_annual": resid_vol_annual,
        "hac_lags": int(hac_lags if hac_lags is not None else _default_hac_lags(n_obs)),
        "factors": factors,
        "dominant_factor": dominant,
    }


def _default_hac_lags(n_obs: int) -> int:
    """Newey-West (1994) automatic lag rule of thumb: floor(4*(T/100)^(2/9))."""
    return max(1, int(math.floor(4.0 * (n_obs / 100.0) ** (2.0 / 9.0))))
