from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from validation_lab.benchmarks import benchmark_family_report
from validation_lab.cost_stress import cost_stress_from_returns
from validation_lab.regimes import (
    bull_bear_slices,
    rate_stress_slice,
    vol_regime_slices,
)
from validation_lab.validation import (
    block_bootstrap_sharpe_ci,
    purged_embargoed_walk_forward,
)

# ---------------------------------------------------------------------------
# block_bootstrap_sharpe_ci
# ---------------------------------------------------------------------------


def _equity_from_returns(returns: np.ndarray) -> pd.Series:
    idx = pd.date_range("2024-01-02", periods=len(returns), freq="B")
    return pd.Series((1.0 + returns).cumprod(), index=idx)


def test_block_bootstrap_returns_finite_ci_for_random_returns() -> None:
    rng = np.random.default_rng(7)
    returns = rng.normal(loc=0.0008, scale=0.01, size=300)
    equity = _equity_from_returns(returns)
    out = block_bootstrap_sharpe_ci(equity, block_size=21, n_bootstrap=200)
    assert "observed_sharpe" in out
    assert out["ci_lower"] <= out["observed_sharpe"] <= out["ci_upper"]
    assert 0.0 <= out["prob_positive"] <= 1.0
    assert out["block_size"] == 21


def test_block_bootstrap_rejects_zero_block_size() -> None:
    equity = pd.Series([1.0, 1.01, 1.02])
    with pytest.raises(ValueError):
        block_bootstrap_sharpe_ci(equity, block_size=0)


def test_block_bootstrap_short_series_returns_error() -> None:
    equity = pd.Series([1.0, 1.01])
    out = block_bootstrap_sharpe_ci(equity, block_size=2)
    assert "error" in out


# ---------------------------------------------------------------------------
# purged_embargoed_walk_forward
# ---------------------------------------------------------------------------


def test_purged_walk_forward_returns_expected_window_count() -> None:
    rng = np.random.default_rng(11)
    returns = rng.normal(loc=0.0005, scale=0.01, size=260)
    equity = _equity_from_returns(returns)
    out = purged_embargoed_walk_forward(equity, n_windows=5, label_horizon=1, embargo=2)
    assert out["n_windows"] == 5
    assert out["purge_bars"] == 3
    assert isinstance(out["consistency_rate"], float)


def test_purged_walk_forward_requires_minimum_bars() -> None:
    equity = pd.Series(range(1, 8))
    out = purged_embargoed_walk_forward(equity, n_windows=5)
    assert "error" in out


# ---------------------------------------------------------------------------
# Regime slicing
# ---------------------------------------------------------------------------


def test_bull_bear_slices_partition_by_benchmark_trend() -> None:
    idx = pd.date_range("2024-01-01", periods=400, freq="B")
    # Benchmark is a clean upward drift → bull dominates.
    benchmark = pd.Series(np.linspace(100, 200, len(idx)), index=idx)
    equity = pd.Series(np.linspace(1.0, 1.5, len(idx)), index=idx)
    out = bull_bear_slices(equity, benchmark, trend_lookback=50)
    assert out["bull"]["n_bars"] > out["bear"]["n_bars"]


def test_vol_regime_slices_emit_high_and_low_partitions() -> None:
    rng = np.random.default_rng(3)
    idx = pd.date_range("2024-01-01", periods=300, freq="B")
    benchmark_returns = rng.normal(scale=0.012, size=len(idx))
    benchmark = pd.Series((1.0 + benchmark_returns).cumprod() * 100, index=idx)
    equity = pd.Series((1.0 + rng.normal(scale=0.01, size=len(idx))).cumprod(), index=idx)
    out = vol_regime_slices(equity, benchmark, vol_lookback=21)
    assert out["high_vol"]["n_bars"] > 0
    assert out["low_vol"]["n_bars"] > 0


def test_rate_stress_slice_filters_stress_quantile() -> None:
    idx = pd.date_range("2024-01-01", periods=300, freq="B")
    rates = pd.Series(np.linspace(100, 80, len(idx)), index=idx)
    equity = pd.Series(np.linspace(1.0, 1.2, len(idx)), index=idx)
    out = rate_stress_slice(equity, rates, change_lookback=20, stress_quantile=0.25)
    assert out["stressed"]["n_bars"] > 0


# ---------------------------------------------------------------------------
# Benchmark family
# ---------------------------------------------------------------------------


def test_benchmark_family_marks_members_beating_strategy() -> None:
    rng = np.random.default_rng(1)
    idx = pd.date_range("2024-01-01", periods=400, freq="B")
    # Strategy: noisy walk with weak positive drift.
    strat_returns = rng.normal(loc=0.0001, scale=0.012, size=len(idx))
    strategy = pd.Series((1.0 + strat_returns).cumprod(), index=idx)
    # Benchmark: same noise profile but stronger drift → higher Sharpe.
    bench_returns = rng.normal(loc=0.001, scale=0.012, size=len(idx))
    benchmark = pd.Series((1.0 + bench_returns).cumprod() * 100, index=idx)
    report = benchmark_family_report(
        strategy, benchmark_close=benchmark, primary_metric="sharpe"
    )
    assert "benchmark" in report.members_beating_strategy


def test_benchmark_family_falls_back_to_sharpe_on_bad_metric() -> None:
    idx = pd.date_range("2024-01-01", periods=100, freq="B")
    strategy = pd.Series(np.linspace(1.0, 1.05, len(idx)), index=idx)
    report = benchmark_family_report(strategy, primary_metric="bogus_metric")
    assert report.primary_metric == "sharpe"


def test_benchmark_family_reports_beta_per_member() -> None:
    rng = np.random.default_rng(7)
    idx = pd.date_range("2024-01-01", periods=400, freq="B")
    bench_returns = rng.normal(loc=0.0005, scale=0.01, size=len(idx))
    benchmark = pd.Series((1.0 + bench_returns).cumprod() * 100, index=idx)
    strategy = pd.Series((1.0 + bench_returns * 0.5).cumprod(), index=idx)
    report = benchmark_family_report(strategy, benchmark_close=benchmark)
    by_name = {c.name: c for c in report.family}
    assert by_name["benchmark"].beta == pytest.approx(1.0, abs=0.02)
    assert by_name["cash"].beta == pytest.approx(0.0, abs=1e-9)
    assert report.strategy.beta == pytest.approx(0.5, abs=0.02)
    payload = report.to_dict()
    assert "beta" in payload["strategy"]


def test_benchmark_family_can_exclude_equal_weight_member() -> None:
    rng = np.random.default_rng(3)
    idx = pd.date_range("2024-01-01", periods=300, freq="B")
    strategy = pd.Series(np.linspace(1.0, 1.10, len(idx)), index=idx)
    universe = pd.DataFrame(
        (1.0 + rng.normal(0.002, 0.01, size=(len(idx), 5))).cumprod(axis=0) * 50,
        index=idx,
        columns=list("ABCDE"),
    )
    with_ew = benchmark_family_report(strategy, universe_close=universe)
    assert any(c.name == "equal_weight" for c in with_ew.family)
    without_ew = benchmark_family_report(
        strategy, universe_close=universe, include_equal_weight=False
    )
    assert not any(c.name == "equal_weight" for c in without_ew.family)
    assert "equal_weight" not in without_ew.members_beating_strategy


# ---------------------------------------------------------------------------
# Cost stress (lightweight proxy path)
# ---------------------------------------------------------------------------


def test_cost_stress_from_returns_reports_monotone_sharpes() -> None:
    rng = np.random.default_rng(0)
    returns = pd.Series(rng.normal(loc=0.001, scale=0.01, size=300))
    out = cost_stress_from_returns(returns)
    sharpes = [cell["net_sharpe"] for cell in out["cells"]]
    # Heavier cost monotonically reduces net Sharpe.
    assert sharpes == sorted(sharpes, reverse=True)
    assert out["fragility_gap"] >= 0.0
