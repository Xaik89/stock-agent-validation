from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from validation_lab.validation_extras import ValidationExtrasConfig

from validation_lab.costs import CostModel
from validation_lab.engine import run_weight_backtest
from validation_lab.validation import (
    CompletedTrade,
    _path_metrics,
    ExecutionModel,
    bootstrap_sharpe_ci,
    monte_carlo_test,
    permutation_test,
    reconstruct_completed_trades,
    run_validation,
    walk_forward_analysis,
)


def test_reconstruct_completed_trades_simple() -> None:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    # Buy AAA at 100 on Jan 2 (weight 1.0)
    # Price changes to 110 on Jan 3 (weight 1.0)
    # Price changes to 120 on Jan 4 (weight 0.0) -> Closed!
    # Price changes to 130 on Jan 5 (weight 0.0)
    close = pd.DataFrame({"AAA": [100.0, 110.0, 120.0, 130.0]}, index=dates)
    weights = pd.DataFrame({"AAA": [1.0, 1.0, 0.0, 0.0]}, index=dates)
    cost_model = CostModel(transaction_bps=0.0, slippage_bps=0.0)

    # Run backtest to get equity curve
    result = run_weight_backtest(
        close=close,
        target_weights=weights,
        benchmark_symbol=None,
        initial_cash=100000.0,
        cost_model=cost_model,
    )

    trades = reconstruct_completed_trades(close, weights, result.equity, cost_model)

    # There should be exactly 1 completed trade
    assert len(trades) == 1
    t = trades[0]
    assert t.symbol == "AAA"
    assert t.direction == 1
    assert t.entry_price == 100.0
    assert t.exit_price == 120.0
    assert t.entry_time == pd.Timestamp("2024-01-02")
    assert t.exit_time == pd.Timestamp("2024-01-04")
    # PnL raw: (120 - 100) * size
    # size = 100000.0 * 1.0 / 100.0 = 1000 shares
    # PnL = 20 * 1000 = 20000.0
    assert abs(t.pnl - 20000.0) < 1e-6
    assert abs(t.pnl_pct - 0.20) < 1e-6
    assert t.holding_days == 2


def test_reconstruct_completed_trades_with_costs() -> None:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    close = pd.DataFrame({"AAA": [100.0, 110.0, 120.0]}, index=dates)
    weights = pd.DataFrame({"AAA": [1.0, 1.0, 0.0]}, index=dates)
    # cost model with 50 bps total cost rate (50 bps = 0.005)
    cost_model = CostModel(transaction_bps=25.0, slippage_bps=25.0)

    result = run_weight_backtest(
        close=close,
        target_weights=weights,
        benchmark_symbol=None,
        initial_cash=100000.0,
        cost_model=cost_model,
    )

    trades = reconstruct_completed_trades(close, weights, result.equity, cost_model)

    assert len(trades) == 1
    t = trades[0]
    # Entry costs 500 on the initial 100k. The final fee is 0.5% of prior NAV.
    expected = 99_500 * 1.1 * (120 / 110 - 0.005) - 100_000
    assert t.pnl == pytest.approx(expected)
    assert result.metrics["profit"] == pytest.approx(expected)


def test_monte_carlo_test_basic() -> None:
    trades = [
        CompletedTrade(
            symbol="A",
            direction=1,
            entry_price=10.0,
            exit_price=11.0,
            entry_time=pd.Timestamp("2024-01-01"),
            exit_time=pd.Timestamp("2024-01-02"),
            size=100,
            pnl=100.0,
            pnl_pct=0.10,
            holding_days=1,
        ),
        CompletedTrade(
            symbol="B",
            direction=1,
            entry_price=10.0,
            exit_price=9.0,
            entry_time=pd.Timestamp("2024-01-02"),
            exit_time=pd.Timestamp("2024-01-03"),
            size=100,
            pnl=-100.0,
            pnl_pct=-0.10,
            holding_days=1,
        ),
        CompletedTrade(
            symbol="C",
            direction=1,
            entry_price=10.0,
            exit_price=12.0,
            entry_time=pd.Timestamp("2024-01-03"),
            exit_time=pd.Timestamp("2024-01-04"),
            size=100,
            pnl=200.0,
            pnl_pct=0.20,
            holding_days=1,
        ),
    ]
    res = monte_carlo_test(trades, 10000.0, n_simulations=50)
    assert "p_value_sharpe" in res
    assert "p_value_max_dd" in res
    assert res["n_trades"] == 3
    # (count + 1) / (n + 1): the observed path counts as one draw under the null,
    # so the p-value can never be exactly 0 and is bounded by 1.
    floor = round(1 / (50 + 1), 4)
    assert res["p_value_sharpe"] >= floor
    assert res["p_value_max_dd"] >= floor
    assert res["p_value_sharpe"] <= 1.0


def test_monte_carlo_bars_per_year_scales() -> None:
    # The observed (unshuffled) path Sharpe must annualize on the supplied
    # calendar: switching 252 -> 1008 bars/year scales actual_sharpe by sqrt(4)=2.
    trades = [
        CompletedTrade(
            symbol="A", direction=1, entry_price=10.0, exit_price=11.0,
            entry_time=pd.Timestamp("2024-01-01"), exit_time=pd.Timestamp("2024-01-02"),
            size=100, pnl=100.0, pnl_pct=0.10, holding_days=1,
        ),
        CompletedTrade(
            symbol="B", direction=1, entry_price=10.0, exit_price=9.0,
            entry_time=pd.Timestamp("2024-01-02"), exit_time=pd.Timestamp("2024-01-03"),
            size=100, pnl=-100.0, pnl_pct=-0.10, holding_days=1,
        ),
        CompletedTrade(
            symbol="C", direction=1, entry_price=10.0, exit_price=12.0,
            entry_time=pd.Timestamp("2024-01-03"), exit_time=pd.Timestamp("2024-01-04"),
            size=100, pnl=200.0, pnl_pct=0.20, holding_days=1,
        ),
    ]
    base = monte_carlo_test(trades, 10000.0, n_simulations=50)
    scaled = monte_carlo_test(trades, 10000.0, n_simulations=50, bars_per_year=1008)
    # Both reports round independently to four decimals. Compute the exact
    # reference before annualizing and rounding, including the first trade.
    returns = np.array([100 / 10000, -100 / 10100, 200 / 10000])
    daily = returns.mean() / returns.std()
    assert base["actual_sharpe"] == round(daily * np.sqrt(252), 4)
    assert scaled["actual_sharpe"] == round(daily * np.sqrt(1008), 4)


def test_engine_forwards_periods_per_year_to_validation() -> None:
    # Regression for the latent intraday bug: run_validation must annualize on the
    # run's periods_per_year, not a hardcoded 252. With rf=0 and no costs the
    # bootstrap's observed Sharpe equals the headline net Sharpe only when both use
    # the same calendar; pre-fix they diverged by sqrt(1008/252) = 2.
    n = 60
    dates = pd.date_range("2022-01-03", periods=n, freq="B")
    rng = np.random.default_rng(0)
    prices = 100.0 * np.exp(rng.normal(0.001, 0.01, n).cumsum())
    close = pd.DataFrame({"AAA": prices}, index=dates)
    weights = pd.DataFrame({"AAA": [1.0] * n}, index=dates)
    result = run_weight_backtest(
        close=close,
        target_weights=weights,
        benchmark_symbol=None,
        initial_cash=100000.0,
        cost_model=CostModel(transaction_bps=0.0, slippage_bps=0.0),
        periods_per_year=1008,
        risk_free_rate=0.0,
    )
    headline = result.metrics["sharpe_net"]
    boot = result.validation["bootstrap"]["observed_sharpe"]
    assert headline != 0.0
    assert boot == round(headline, 4)


def test_force_flat_at_bar_end_charges_round_trip_and_keeps_daily_trades() -> None:
    dates = pd.bdate_range("2024-01-02", periods=4)
    close = pd.DataFrame({"AAA": [100.0, 101.0, 102.0, 103.0]}, index=dates)
    weights = pd.DataFrame({"AAA": [1.0, 1.0, 1.0, 0.0]}, index=dates)
    result = run_weight_backtest(
        close=close,
        target_weights=weights,
        benchmark_symbol=None,
        initial_cash=100_000.0,
        cost_model=CostModel(transaction_bps=1.0, slippage_bps=0.0),
        force_flat_at_bar_end=True,
        validation_n_permutations=1,
    )

    assert np.allclose(result.equity["turnover"], [0.0, 2.0, 2.0, 2.0])
    assert np.allclose(result.equity["trading_cost_return"], [0.0, 0.0002, 0.0002, 0.0002])
    assert result.completed_trades is not None
    assert len(result.completed_trades) == 3
    assert (result.completed_trades["holding_days"] == 0).all()
    assert result.validation["trade_summary"]["total_trades"] == 3
    assert result.trades.delta_weight.tolist() == [1., -1.] * 3
    assert result.trades.price.tolist() == [100., 101., 101., 102., 102., 103.]


def test_bootstrap_sharpe_ci_basic() -> None:
    equity = pd.Series([100.0, 101.0, 102.0, 101.5, 102.5, 103.0])
    res = bootstrap_sharpe_ci(equity, n_bootstrap=50)
    assert "observed_sharpe" in res
    assert "ci_lower" in res
    assert "ci_upper" in res


def test_walk_forward_analysis_basic() -> None:
    equity = pd.Series([100.0] * 12)
    trades = []
    # 3 windows
    res = walk_forward_analysis(equity, trades, n_windows=3)
    assert res["n_windows"] == 3
    assert len(res["windows"]) == 3
    assert res["windows"][0]["return"] == 0.0


def test_run_validation_end_to_end() -> None:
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
    )

    res = run_validation(
        model=ExecutionModel.from_close(close, weights, cost_model),
        equity=result.equity["equity"],
        equity_df=result.equity,
        initial_capital=100000.0,
    )

    assert "monte_carlo" in res
    assert "bootstrap" in res
    assert "walk_forward" in res
    assert "trade_summary" in res
    assert res["trade_summary"]["total_trades"] == 2
    # The raw, undeflated single-config significance is always recorded (even at
    # the default n_trials=1, where no trial-deflated block is written), so a plain
    # backtest still carries an honest "is this Sharpe real on its own" number.
    assert "deflated_sharpe_raw" in res
    assert res["deflated_sharpe_raw"]["n_trials"] == 1.0
    assert "deflated_sharpe" not in res  # n_trials=1: no multiple-testing deflation


def test_run_validation_raw_dsr_is_undeflated_vs_trial_count() -> None:
    """deflated_sharpe_raw ignores n_trials; deflated_sharpe penalizes it."""
    rng = np.random.default_rng(7)
    n = 400
    rets = 0.0006 + 0.01 * rng.standard_normal(n)
    equity = pd.Series((1.0 + rets).cumprod() * 100000.0)
    equity.index = pd.date_range("2020-01-01", periods=n, freq="B")
    close = pd.DataFrame({"AAA": equity.to_numpy()}, index=equity.index)
    weights = pd.DataFrame({"AAA": np.ones(n)}, index=equity.index)
    cost_model = CostModel(transaction_bps=0.0, slippage_bps=0.0)
    model = ExecutionModel.from_close(close, weights, cost_model)

    res = run_validation(
        model=model,
        equity=equity,
        equity_df=pd.DataFrame({"equity": equity}),
        initial_capital=100000.0,
        n_trials=200,
    )

    raw = res["deflated_sharpe_raw"]
    deflated = res["deflated_sharpe"]
    assert raw["n_trials"] == 1.0
    assert deflated["n_trials"] == 200.0
    # Same observed Sharpe, but the trial-deflated probability is strictly lower
    # (higher p-value): the family/program penalty raises the bar, the raw one does
    # not -- which is exactly why the raw number is the fair cross-experiment metric.
    assert raw["observed_sharpe"] == deflated["observed_sharpe"]
    assert deflated["dsr_p_value"] >= raw["dsr_p_value"]


def _reference_totals(prices, weights, equity, costs, volume, capital):
    """Scalar cash-flow oracle per asset, independent of the ledger's lot rules."""
    expected = {}
    for symbol in weights.columns:
        held = pnl = impact = 0.0
        previous = None
        nav = capital
        for date in weights.index:
            price = prices.at[date, symbol]
            if held:
                pnl += held * nav * (price / previous - 1)
            target = weights.at[date, symbol]
            change = abs(target - held)
            participation = change * capital / volume.at[date, symbol]
            impact += nav * change * costs.impact_coef * np.sqrt(participation)
            pnl -= nav * change * costs.total_rate
            nav, held, previous = equity.at[date, "equity"], target, price
        expected[symbol] = pnl - impact, impact
    return expected


def test_reconstruct_completed_trades_matches_scalar_reference() -> None:
    # Randomized scenario exercising every branch: opens, size increases,
    # partial reductions, full closes, direction reversals (short weights),
    # an end-of-window unwind, a late-incepting symbol (leading NaN prices),
    # and square-root impact charges.
    rng = np.random.default_rng(11)
    n, syms = 120, ["AAA", "BBB", "CCC", "DDD"]
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.02, (n, len(syms))), axis=0),
        index=dates,
        columns=syms,
    )
    prices.iloc[:30, 3] = np.nan  # DDD incepts late
    weights = pd.DataFrame(0.0, index=dates, columns=syms)
    for j in range(len(syms)):
        # New random target every ~7 bars, in [-0.6, 0.6] (reversals included),
        # snapped to zero ~30% of the time (full closes).
        for start in range(0, n, 7):
            w = float(rng.uniform(-0.6, 0.6))
            if rng.random() < 0.3:
                w = 0.0
            weights.iloc[start : start + 7, j] = w
    weights.iloc[:30, 3] = 0.0  # nothing held before inception
    equity = pd.DataFrame(
        {"equity": 100000.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.01, n))},
        index=dates,
    )
    dollar_volume = pd.DataFrame(
        rng.uniform(1e6, 5e7, (n, len(syms))), index=dates, columns=syms
    )
    cost_model = CostModel(transaction_bps=5.0, slippage_bps=5.0, impact_coef=0.1)

    fast = reconstruct_completed_trades(
        prices, weights, equity, cost_model, dollar_volume=dollar_volume,
        capital_base=100000.0,
    )
    expected = _reference_totals(prices, weights, equity, cost_model, dollar_volume, 100000.)
    assert len(fast) > 20
    for name, (pnl, impact) in expected.items():
        trades = [t for t in fast if t.symbol == name]
        assert sum(t.pnl for t in trades) == pytest.approx(pnl)
        assert sum(t.impact_dollars for t in trades) == pytest.approx(impact)
        assert all(t.entry_time <= t.exit_time and t.size > 0 for t in trades)
        assert sum(t.marked for t in trades) == int(weights[name].iloc[-1] != 0)


def test_constant_half_weight_rebalances_through_price_round_trip():
    dates = pd.bdate_range("2020-01-01", periods=3)
    prices = pd.DataFrame({"A": [100., 200., 100.]}, index=dates)
    weights = pd.DataFrame({"A": [.5, .5, 0.]}, index=dates)
    result = run_weight_backtest(prices, weights, None, 100.,
                                 CostModel(transaction_bps=0, slippage_bps=0))
    assert result.metrics["ending_equity"] == pytest.approx(112.5)
    assert result.completed_trades.pnl.tolist() == pytest.approx([12.5])


def test_path_counts_first_loss_and_initial_peak():
    metrics = _path_metrics(np.array([-20., 5., 5.]), 100., bars_per_year=1)
    returns = np.array([-.2, 5 / 80, 5 / 85])
    assert metrics["max_dd"] == pytest.approx(-.2)
    assert metrics["sharpe"] == pytest.approx(returns.mean() / returns.std())


@pytest.mark.parametrize("timing, flat", [("close", False), ("next_open", False), ("close", True)])
def test_ledger_fills_and_sharpes_reconcile(timing, flat):
    dates = pd.bdate_range("2020-01-01", periods=60)
    rng = np.random.default_rng(9)
    prices = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, .01, (60, 2)), axis=0),
                          index=dates, columns=["X", "Y"])
    opening = prices * (1 + rng.normal(0, .007, prices.shape))
    weights = pd.DataFrame([[1.2, -.3], [1.2, -.3], [.5, -.5], [-.5, .9], [0., .7]] * 12,
                           index=dates, columns=prices.columns)
    result = run_weight_backtest(
        prices, weights, None, 100_000., CostModel(transaction_bps=1., slippage_bps=2.,
                                                 impact_coef=.003),
        fill_timing=timing, open_prices=opening, dollar_volume=prices * 1e4,
        force_flat_at_bar_end=flat, financing_rate_annual=.07, risk_free_rate=.05,
        validation_extras_config=ValidationExtrasConfig(permutation_n=5),
        validation_n_permutations=5, n_trials=4,
    )
    eq = result.equity
    prior = eq.equity.shift(1, fill_value=100_000.)
    fills = result.trades
    assert result.completed_trades.pnl.sum() == pytest.approx(eq.equity.iloc[-1] - 100_000.)
    assert fills.estimated_cost.sum() == pytest.approx((prior * eq.trading_cost_return).sum())
    by_date = fills.delta_weight.abs().groupby(fills.date).sum().reindex(dates, fill_value=0)
    np.testing.assert_allclose(by_date, eq.turnover)
    if timing == "next_open":
        last = result.completed_trades.query("marked")
        assert len(last) == 2
        for row in last.itertuples():
            assert row.exit_price == prices.at[dates[-1], row.symbol]
    headline = result.metrics["sharpe_net"]
    diag = result.validation_extras
    for score in (result.validation["bootstrap"], result.validation["permutation"],
                  result.validation["deflated_sharpe"], diag["block_bootstrap"],
                  diag["permutation_block"]):
        assert score["observed_sharpe"] == pytest.approx(headline, abs=5.1e-5)
    assert result.validation["deflated_sharpe"]["n_observations"] == len(prices)
    # The grid at the engine's linear fees must preserve financing and turnover.
    benchmark = next(cell for cell in diag["cost_stress"]["cells"]
                     if cell["transaction_bps"] == 1 and cell["slippage_bps"] == 2
                     and cell["impact_coef"] == 0)
    excess = eq.gross_return - eq.financing_return - eq.turnover * .0003 - .05 / 252
    assert benchmark["net_sharpe"] == pytest.approx(
        np.sqrt(252) * excess.mean() / excess.std(ddof=0), abs=5.1e-5
    )
