from __future__ import annotations

import numpy as np
import pandas as pd

from validation_lab.capacity import estimate_capacity
from validation_lab.costs import CostModel
from validation_lab.engine import run_weight_backtest
from validation_lab.metrics import calculate_metrics
from validation_lab.validation import ExecutionModel, permutation_test


def _equity_from_returns(net_returns: pd.Series) -> pd.DataFrame:
    equity_values = 100_000.0 * (1.0 + net_returns).cumprod()
    return pd.DataFrame(
        {
            "gross_return": net_returns,
            "net_return": net_returns,
            "cost_return": pd.Series(0.0, index=net_returns.index),
            "turnover": pd.Series(0.0, index=net_returns.index),
            "exposure": pd.Series(1.0, index=net_returns.index),
            "equity": equity_values,
        },
        index=net_returns.index,
    )


def test_risk_free_rate_lowers_sharpe() -> None:
    dates = pd.bdate_range("2024-01-01", periods=60)
    rng = np.random.default_rng(0)
    returns = pd.Series(rng.normal(0.0008, 0.01, 60), index=dates)
    equity = _equity_from_returns(returns)

    base = calculate_metrics(equity, risk_free_rate=0.0)
    with_rf = calculate_metrics(equity, risk_free_rate=0.04)

    assert with_rf["sharpe_net"] < base["sharpe_net"]
    assert with_rf["risk_free_rate"] == 0.04


def test_benchmark_relative_metrics_when_strategy_mirrors_benchmark() -> None:
    dates = pd.bdate_range("2024-01-01", periods=60)
    rng = np.random.default_rng(1)
    bench_returns = rng.normal(0.0005, 0.01, 60)
    benchmark_close = pd.Series(100.0 * np.cumprod(1.0 + bench_returns), index=dates)
    net_returns = benchmark_close.pct_change().fillna(0.0)
    equity = _equity_from_returns(net_returns)

    metrics = calculate_metrics(equity, benchmark_close=benchmark_close)

    assert abs(metrics["beta"] - 1.0) < 1e-6
    assert abs(metrics["alpha"]) < 1e-6
    assert abs(metrics["tracking_error"]) < 1e-9
    assert abs(metrics["information_ratio"]) < 1e-6


def test_execution_lag_delays_returns() -> None:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    close = pd.DataFrame({"AAA": [100.0, 110.0, 121.0, 133.1]}, index=dates)
    weights = pd.DataFrame({"AAA": [1.0, 1.0, 1.0, 1.0]}, index=dates)
    cost_model = CostModel(transaction_bps=0.0, slippage_bps=0.0)

    base = run_weight_backtest(close, weights, None, 100_000.0, cost_model, execution_lag=0)
    lagged = run_weight_backtest(close, weights, None, 100_000.0, cost_model, execution_lag=1)

    # A one-bar fill delay forgoes the first day of gains, so the book ends lower.
    assert lagged.metrics["ending_equity"] < base.metrics["ending_equity"]


def test_estimate_capacity_uses_participation_cap() -> None:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    applied = pd.DataFrame({"AAA": [1.0, 0.0, 1.0]}, index=dates)
    equity = pd.DataFrame({"equity": [100_000.0, 100_000.0, 100_000.0]}, index=dates)
    dollar_volume = pd.DataFrame({"AAA": [1_000_000.0, 1_000_000.0, 1_000_000.0]}, index=dates)

    cap = estimate_capacity(applied, equity, dollar_volume, participation_cap=0.10)

    # Each rebalance flips the full position: |delta|/ADV = 1/1e6, so a 10% cap
    # implies capacity = 0.10 / 1e-6 = 100_000, with 10% participation at this AUM.
    assert abs(cap["capacity_usd"] - 100_000.0) < 1e-3
    assert abs(cap["adv_participation"] - 0.10) < 1e-9


def test_permutation_test_flags_real_signal_edge() -> None:
    dates = pd.bdate_range("2024-01-01", periods=200)
    rng = np.random.default_rng(3)
    returns = rng.normal(0.0005, 0.02, 200)
    close = pd.DataFrame({"AAA": 100.0 * np.cumprod(1.0 + returns)}, index=dates)

    # Construct a held book that is long exactly on the days the asset rises. Because
    # permutation_test holds weights.shift(1), set weights[k] = 1 when returns[k+1] > 0.
    weight_values = np.zeros(200)
    weight_values[:-1] = (returns[1:] > 0).astype(float)
    weights = pd.DataFrame({"AAA": weight_values}, index=dates)
    cost_model = CostModel(transaction_bps=0.0, slippage_bps=0.0)

    model = ExecutionModel.from_close(close, weights, cost_model)
    res = permutation_test(model, n_permutations=300)

    # Perfectly-timed weights should beat almost every random return ordering.
    assert res["p_value_sharpe"] < 0.1
    assert res["n_permutations"] == 300


def test_permutation_observed_sharpe_matches_executable_net_under_next_open_impact() -> None:
    dates = pd.bdate_range("2024-01-01", periods=80)
    rng = np.random.default_rng(7)
    close_vals = 100.0 * np.cumprod(1.0 + rng.normal(0.0008, 0.015, 80))
    close = pd.DataFrame({"AAA": close_vals}, index=dates)
    # Opens sit off the prior close by an overnight gap so the overnight/intraday split
    # is material; a close-only proxy cannot reproduce it.
    gaps = rng.normal(0.0, 0.01, 80)
    open_vals = close["AAA"].shift(1).fillna(close_vals[0]).to_numpy() * (1.0 + gaps)
    open_df = pd.DataFrame({"AAA": open_vals}, index=dates)
    # Alternate in/out so there is real turnover for market impact to bite.
    weights = pd.DataFrame({"AAA": np.where(np.arange(80) % 2 == 0, 1.0, 0.0)}, index=dates)
    dollar_volume = pd.DataFrame({"AAA": np.full(80, 10_000_000.0)}, index=dates)
    cost_model = CostModel(transaction_bps=5.0, slippage_bps=5.0, impact_coef=0.1)

    result = run_weight_backtest(
        close=close,
        target_weights=weights,
        benchmark_symbol=None,
        initial_cash=1_000_000.0,
        cost_model=cost_model,
        fill_timing="next_open",
        open_prices=open_df,
        dollar_volume=dollar_volume,
    )

    net = result.equity["net_return"].to_numpy(dtype=float)
    expected = float(net.mean() / (net.std() + 1e-10) * np.sqrt(252))

    assert result.validation is not None
    observed = result.validation["permutation"]["observed_sharpe"]
    # The permutation replays the executable model (overnight/intraday split + impact),
    # so its observed Sharpe equals the executable net Sharpe up to 4-dp rounding.
    assert abs(observed - round(expected, 4)) < 1e-4

    # A close-only proxy ignores the fill-timing split and market impact, so it diverges
    # from the executable Sharpe -- the failure mode this wiring closes.
    proxy = permutation_test(ExecutionModel.from_close(close, weights, cost_model))
    assert abs(proxy["observed_sharpe"] - expected) > 1e-3
