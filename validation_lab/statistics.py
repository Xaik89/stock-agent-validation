from __future__ import annotations

import math
from itertools import combinations
from statistics import NormalDist

import numpy as np


def compute_returns_stats(returns: np.ndarray) -> dict[str, float]:
    """Compute mean, std, skewness, kurtosis of return series.

    Uses Pearson definition of kurtosis (where normal distribution kurtosis = 3.0).
    """
    returns = np.asarray(returns)
    n = len(returns)
    if n < 2:
        return {"mean": 0.0, "std": 0.0, "skewness": 0.0, "kurtosis": 3.0}

    mean = float(np.mean(returns))
    std = float(np.std(returns, ddof=1))
    if std == 0.0:
        return {"mean": mean, "std": 0.0, "skewness": 0.0, "kurtosis": 3.0}

    diff = returns - mean
    m2 = np.mean(diff**2)
    m3 = np.mean(diff**3)
    m4 = np.mean(diff**4)

    skew = float(m3 / (m2**1.5)) if m2 > 0 else 0.0
    kurt = float(m4 / (m2**2)) if m2 > 0 else 3.0

    return {
        "mean": mean,
        "std": std,
        "skewness": skew,
        "kurtosis": kurt,
    }


def deflated_sharpe_ratio(
    observed_sharpe: float,
    n_trials: int,
    n_observations: int,
    returns_skewness: float = 0.0,
    returns_kurtosis: float = 3.0,
    annualization_factor: int = 252,
    cross_trial_sharpe_std: float | None = None,
) -> dict[str, float | None]:
    """Compute the Deflated Sharpe Ratio.

    Based on Bailey & López de Prado (2014). The DSR adjusts the observed Sharpe ratio
    for the number of trials (strategies tested), skewness, and kurtosis of returns.

    The canonical expected-maximum term scales by the dispersion of Sharpe ratios
    *across the trials searched* (√V̂). When ``cross_trial_sharpe_std`` (an
    annualized std across trial Sharpes) is supplied it is used for that scaling;
    otherwise we fall back to the single-config Lo (2002) estimator std as a
    conservative proxy. The z-score denominator always stays the Lo estimator std
    (the standard error of the *selected* strategy's Sharpe). The output echoes
    the inputs (skewness, kurtosis, estimator std, annualization, cross-trial std)
    so a caller can recompute the deflation later without re-running the backtest.
    """
    if n_observations < 2:
        return {
            "observed_sharpe": float(observed_sharpe),
            "expected_max_sharpe": 0.0,
            "dsr_p_value": 1.0,
            "dsr_significant": 0.0,
            "n_trials": float(n_trials),
            "n_observations": float(n_observations),
            "returns_skewness": float(returns_skewness),
            "returns_kurtosis": float(returns_kurtosis),
            "annualization_factor": float(annualization_factor),
            "sharpe_estimator_std": 0.0,
            "cross_trial_sharpe_std": (
                float(cross_trial_sharpe_std)
                if cross_trial_sharpe_std is not None
                else None
            ),
        }

    # 1. Convert observed Sharpe to daily (non-annualized)
    obs_sharpe_daily = observed_sharpe / math.sqrt(annualization_factor)

    # 2. Variance of the daily Sharpe estimator (Lo 2002)
    # var(SR) = [1 - γ3*SR + (γ4-1)/4 * SR²] / T
    var_sharpe_daily = (
        1.0 - returns_skewness * obs_sharpe_daily +
        ((returns_kurtosis - 1.0) / 4.0) * (obs_sharpe_daily**2)
    ) / n_observations
    std_sharpe_daily = math.sqrt(max(var_sharpe_daily, 1e-12))

    # Dispersion used to scale the expected maximum: cross-trial std when supplied
    # (canonical √V̂), else the Lo estimator std (documented fallback).
    if cross_trial_sharpe_std is not None and cross_trial_sharpe_std > 0.0:
        dispersion_daily = cross_trial_sharpe_std / math.sqrt(annualization_factor)
    else:
        dispersion_daily = std_sharpe_daily

    # 3. Expected maximum daily Sharpe from N trials
    if n_trials > 1:
        gamma = 0.57721566490153286  # Euler-Mascheroni constant
        e = math.e

        # Quantiles
        ppf_1 = NormalDist().inv_cdf(1.0 - 1.0 / n_trials)
        ppf_2 = NormalDist().inv_cdf(1.0 - 1.0 / (n_trials * e))

        expected_max_sharpe_daily = dispersion_daily * (
            (1.0 - gamma) * ppf_1 + gamma * ppf_2
        )
    else:
        expected_max_sharpe_daily = 0.0

    expected_max_sharpe = expected_max_sharpe_daily * math.sqrt(annualization_factor)

    # 4. Z-score and DSR
    # DSR = Prob[SR* > 0] => CDF of Z-score
    z_score = (obs_sharpe_daily - expected_max_sharpe_daily) / std_sharpe_daily
    dsr = NormalDist().cdf(z_score)
    dsr_p_value = 1.0 - dsr
    dsr_significant = 1.0 if dsr_p_value <= 0.05 else 0.0

    return {
        "observed_sharpe": float(observed_sharpe),
        "expected_max_sharpe": float(expected_max_sharpe),
        "dsr_p_value": float(dsr_p_value),
        "dsr_significant": float(dsr_significant),
        "n_trials": float(n_trials),
        "n_observations": float(n_observations),
        "returns_skewness": float(returns_skewness),
        "returns_kurtosis": float(returns_kurtosis),
        "annualization_factor": float(annualization_factor),
        "sharpe_estimator_std": float(std_sharpe_daily * math.sqrt(annualization_factor)),
        "cross_trial_sharpe_std": (
            float(cross_trial_sharpe_std)
            if cross_trial_sharpe_std is not None
            else None
        ),
    }


def _sharpe_per_column(block: np.ndarray, annualization_factor: int) -> np.ndarray:
    mean = block.mean(axis=0)
    std = block.std(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sharpe = np.where(std > 0, mean / std, 0.0)
    return sharpe * math.sqrt(annualization_factor)


def probability_of_backtest_overfitting(
    returns_matrix: np.ndarray,
    n_splits: int = 10,
    annualization_factor: int = 252,
) -> dict[str, float]:
    """Probability of Backtest Overfitting via Combinatorially Symmetric CV.

    Implements Bailey, Borwein, Lopez de Prado & Zhu (2017). ``returns_matrix`` has
    one column per candidate configuration and one row per (time-aligned) observation.
    The series is cut into ``n_splits`` contiguous blocks; for every way of splitting
    the blocks into equal in-sample and out-of-sample halves, the in-sample-best config
    is selected and its out-of-sample rank recorded. PBO is the fraction of splits where
    that selection ranks at or below the median. Ties use the first candidate
    in training and average rank in testing. Equal-size blocks drop the tail.
    """
    matrix = np.asarray(returns_matrix, dtype=float)
    if matrix.ndim != 2:
        return {"error": 1.0, "pbo": 1.0}
    if not np.isfinite(matrix).all():
        raise ValueError("returns must be finite")
    n_obs, n_configs = matrix.shape
    if n_configs < 2:
        return {"error": 1.0, "pbo": 1.0, "n_configs": float(n_configs)}
    if n_splits < 2 or n_splits % 2 != 0:
        raise ValueError("n_splits must be a positive even integer")
    if n_obs < n_splits * 2:
        return {"error": 1.0, "pbo": 1.0, "n_observations": float(n_obs)}

    block_size = n_obs // n_splits
    blocks = [matrix[i * block_size : (i + 1) * block_size] for i in range(n_splits)]
    all_blocks = set(range(n_splits))

    logits: list[float] = []
    overfit = 0
    for is_blocks in combinations(range(n_splits), n_splits // 2):
        oos_blocks = sorted(all_blocks - set(is_blocks))
        is_perf = _sharpe_per_column(
            np.vstack([blocks[b] for b in is_blocks]), annualization_factor
        )
        oos_perf = _sharpe_per_column(
            np.vstack([blocks[b] for b in oos_blocks]), annualization_factor
        )
        best = int(np.argmax(is_perf))
        # Rank of the in-sample winner among out-of-sample performances (1 = worst).
        rank = (1 + np.sum(oos_perf < oos_perf[best])
                + 0.5 * (np.sum(oos_perf == oos_perf[best]) - 1))
        omega = min(max(rank / (n_configs + 1), 1e-6), 1.0 - 1e-6)
        lam = math.log(omega / (1.0 - omega))
        logits.append(lam)
        if lam <= 0.0:
            overfit += 1

    arr = np.array(logits)
    n_combinations = len(logits)
    return {
        "pbo": round(overfit / n_combinations, 4),
        "n_configs": float(n_configs),
        "n_splits": float(n_splits),
        "n_combinations": float(n_combinations),
        "n_observations": float(block_size * n_splits),
        "discarded_tail": int(n_obs - block_size * n_splits),
        "logit_mean": round(float(arr.mean()), 4),
        "logit_median": round(float(np.median(arr)), 4),
    }


def deflated_sharpe_from_returns(
    returns: np.ndarray,
    n_trials: int,
    annualization_factor: int = 252,
    cross_trial_sharpe_std: float | None = None,
) -> dict[str, float | None]:
    """Convenience: compute DSR directly from a returns array."""
    returns = np.asarray(returns)
    if len(returns) < 2:
        return deflated_sharpe_ratio(
            observed_sharpe=0.0,
            n_trials=n_trials,
            n_observations=len(returns),
            annualization_factor=annualization_factor,
            cross_trial_sharpe_std=cross_trial_sharpe_std,
        )

    stats = compute_returns_stats(returns)

    mean = stats["mean"]
    # Match the population volatility used in the portfolio and bootstrap.
    std = float(np.std(returns, ddof=0))

    observed_sharpe = (
        float(math.sqrt(annualization_factor) * mean / std)
        if std > 0
        else 0.0
    )

    return deflated_sharpe_ratio(
        observed_sharpe=observed_sharpe,
        n_trials=n_trials,
        n_observations=len(returns),
        returns_skewness=stats["skewness"],
        returns_kurtosis=stats["kurtosis"],
        annualization_factor=annualization_factor,
        cross_trial_sharpe_std=cross_trial_sharpe_std,
    )
