from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from validation_lab.costs import CostModel
from validation_lab.engine import run_weight_backtest
from validation_lab.statistics import (
    compute_returns_stats,
    deflated_sharpe_from_returns,
    deflated_sharpe_ratio,
    probability_of_backtest_overfitting,
)


def test_compute_returns_stats_normal() -> None:
    # Set random seed
    np.random.seed(42)
    # Generate standard normal returns
    returns = np.random.normal(0, 1, 1000)
    stats = compute_returns_stats(returns)

    assert pytest.approx(stats["mean"], abs=0.1) == 0.0
    assert pytest.approx(stats["std"], abs=0.1) == 1.0
    assert pytest.approx(stats["skewness"], abs=0.2) == 0.0
    # Pearson kurtosis for normal is 3.0
    assert pytest.approx(stats["kurtosis"], abs=0.3) == 3.0


def test_deflated_sharpe_ratio_basic() -> None:
    # 1 trial, observed Sharpe = 3.0, T = 252 (1 year)
    # n_trials = 1 should have expected_max_sharpe = 0.0, and DSR should be high
    res_1 = deflated_sharpe_ratio(
        observed_sharpe=3.0,
        n_trials=1,
        n_observations=252,
        returns_skewness=0.0,
        returns_kurtosis=3.0,
        annualization_factor=252,
    )
    assert res_1["expected_max_sharpe"] == 0.0
    assert res_1["dsr_p_value"] < 0.05
    assert res_1["dsr_significant"] == 1.0

    # 100 trials, observed Sharpe = 1.0 (mediocre), T = 252
    # expected max Sharpe should be positive, and DSR should be low
    res_100 = deflated_sharpe_ratio(
        observed_sharpe=1.0,
        n_trials=100,
        n_observations=252,
        returns_skewness=0.0,
        returns_kurtosis=3.0,
        annualization_factor=252,
    )
    assert res_100["expected_max_sharpe"] > 0.0
    # Because of many trials, a mediocre Sharpe of 1.0 is not significant
    assert res_100["dsr_significant"] == 0.0
    assert res_100["dsr_p_value"] > 0.05


def test_deflated_sharpe_from_returns_end_to_end() -> None:
    # Generate returns with slightly positive mean (Sharpe ~ 1.0)
    # T = 500, daily mean = 0.01 / sqrt(252), daily std = 0.01
    np.random.seed(42)
    returns = np.random.normal(0.001, 0.01, 500)

    res = deflated_sharpe_from_returns(returns, n_trials=50, annualization_factor=252)
    assert "observed_sharpe" in res
    assert "expected_max_sharpe" in res
    assert "dsr_p_value" in res
    assert res["n_trials"] == 50.0
    assert res["n_observations"] == 500.0


def test_deflated_sharpe_cross_trial_std_widens_expected_max() -> None:
    # Canonical Bailey-Lopez de Prado scales the expected-max term by the dispersion
    # across trial Sharpes. Supplying a larger cross-trial std must widen the
    # expected maximum and so make the same observed Sharpe less significant.
    base = deflated_sharpe_ratio(observed_sharpe=1.2, n_trials=50, n_observations=756)
    lo_std = base["sharpe_estimator_std"]
    assert isinstance(lo_std, float) and lo_std > 0.0
    wide = deflated_sharpe_ratio(
        observed_sharpe=1.2,
        n_trials=50,
        n_observations=756,
        cross_trial_sharpe_std=lo_std * 3.0,
    )
    assert wide["expected_max_sharpe"] > base["expected_max_sharpe"]
    assert wide["dsr_p_value"] > base["dsr_p_value"]
    for key in (
        "returns_skewness",
        "returns_kurtosis",
        "annualization_factor",
        "sharpe_estimator_std",
    ):
        assert key in base
    assert base["cross_trial_sharpe_std"] is None
    assert wide["cross_trial_sharpe_std"] == lo_std * 3.0


def test_deflated_sharpe_handles_too_few_observations() -> None:
    res = deflated_sharpe_from_returns(np.array([]), n_trials=10, annualization_factor=252)

    assert res["dsr_p_value"] == 1.0
    assert res["dsr_significant"] == 0.0
    assert res["n_observations"] == 0.0


def test_pbo_low_when_one_config_has_persistent_edge() -> None:
    rng = np.random.default_rng(0)
    matrix = rng.normal(0.0, 0.01, (520, 8))
    matrix[:, 0] += 0.002  # config 0 carries a persistent positive drift
    res = probability_of_backtest_overfitting(matrix, n_splits=10)

    # The in-sample winner (config 0) also wins out of sample, so selection generalizes.
    assert res["pbo"] < 0.3
    assert res["n_combinations"] == 252.0


def test_pbo_near_half_for_pure_noise() -> None:
    # PBO for a single matrix has high sampling variance, so test that the estimator is
    # unbiased: averaged over many pure-noise matrices the in-sample winner generalizes
    # no better than a coin flip out of sample.
    pbos = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        matrix = rng.normal(0.0, 0.01, (520, 8))
        pbos.append(probability_of_backtest_overfitting(matrix, n_splits=10)["pbo"])

    assert 0.4 <= float(np.mean(pbos)) <= 0.6


def test_pbo_guards_degenerate_inputs() -> None:
    rng = np.random.default_rng(2)
    single = probability_of_backtest_overfitting(rng.normal(0.0, 1.0, (200, 1)))
    assert "error" in single

    with pytest.raises(ValueError, match="even integer"):
        probability_of_backtest_overfitting(rng.normal(0.0, 1.0, (200, 4)), n_splits=5)


def test_run_validation_integration() -> None:
    dates = pd.to_datetime(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-06", "2024-01-07"]
    )
    close = pd.DataFrame({"AAA": [10.0, 11.0, 12.0, 11.0, 12.0, 13.0]}, index=dates)
    weights = pd.DataFrame({"AAA": [1.0, 1.0, 0.0, 1.0, 1.0, 0.0]}, index=dates)
    cost_model = CostModel(transaction_bps=0.0, slippage_bps=0.0)

    result = run_weight_backtest(
        close=close,
        target_weights=weights,
        benchmark_symbol=None,
        initial_cash=100000.0,
        cost_model=cost_model,
        n_trials=10,
    )

    assert result.validation is not None
    assert "deflated_sharpe" in result.validation
    dsr_info = result.validation["deflated_sharpe"]
    assert dsr_info["n_trials"] == 10.0
    assert dsr_info["n_observations"] == len(dates)  # includes the first bar
