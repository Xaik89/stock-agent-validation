from __future__ import annotations

import numpy as np
import pandas as pd

from validation_lab.costs import CostModel
from validation_lab.engine import run_weight_backtest
from validation_lab.validation import (
    CompletedTrade,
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
    # size = 995 shares (due to costs deducted on day 1)
    # gross pnl = (120 - 100) * 995 = 19900
    # entry cost = 995 * 100 * 0.005 = 497.5
    # exit cost = 995 * 120 * 0.005 = 597
    # net pnl = 19900 - 497.5 - 597 = 18805.5
    assert abs(t.pnl - 18805.5) < 1e-2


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
    assert base["actual_sharpe"] != 0.0
    assert abs(scaled["actual_sharpe"] / base["actual_sharpe"] - 2.0) < 1e-6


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
    assert abs(boot / headline - 1.0) < 0.1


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


def _reference_reconstruct_completed_trades(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    equity: pd.DataFrame,
    cost_model: CostModel,
    dollar_volume: pd.DataFrame | None = None,
    capital_base: float = 0.0,
) -> list[CompletedTrade]:
    """Independent scalar reference for the vectorized trade ledger."""
    from validation_lab.validation import _impact_dollars_at_fill

    previous_weights = target_weights.shift(1).fillna(0.0)
    previous_equity = equity["equity"].shift(1).fillna(float(equity["equity"].iloc[0]))
    open_positions: dict[str, dict] = {}
    completed_trades: list[CompletedTrade] = []

    for date in target_weights.index:
        eq_val = float(previous_equity.loc[date])
        for symbol in target_weights.columns:
            w_target = float(target_weights.loc[date, symbol])
            w_prev = float(previous_weights.loc[date, symbol])
            price = float(prices.loc[date, symbol])
            if price <= 0:
                continue
            pos = open_positions.get(symbol)
            current_qty = pos["qty"] if pos is not None else 0.0
            delta_weight = w_target - w_prev
            if abs(delta_weight) < 1e-12:
                target_qty = current_qty
            else:
                target_qty = (w_target * eq_val) / price
            if abs(target_qty - current_qty) < 1e-8:
                continue
            step_impact = _impact_dollars_at_fill(
                delta_weight=delta_weight,
                capital_base=capital_base,
                cost_model=cost_model,
                dollar_volume=dollar_volume,
                date=date,
                symbol=symbol,
            )
            if pos is None:
                if abs(target_qty) > 1e-8:
                    open_positions[symbol] = {
                        "qty": target_qty,
                        "entry_price": price,
                        "entry_time": date,
                        "cost": abs(target_qty) * price * cost_model.total_rate,
                        "impact": step_impact,
                    }
            else:
                current_qty = pos["qty"]
                direction = 1 if current_qty > 0 else -1
                if (target_qty >= 0 and current_qty >= 0) or (
                    target_qty <= 0 and current_qty <= 0
                ):
                    if abs(target_qty) > abs(current_qty):
                        added_qty = target_qty - current_qty
                        new_cost = pos["cost"] + abs(added_qty) * price * cost_model.total_rate
                        avg_price = (
                            abs(current_qty) * pos["entry_price"] + abs(added_qty) * price
                        ) / abs(target_qty)
                        open_positions[symbol] = {
                            "qty": target_qty,
                            "entry_price": avg_price,
                            "entry_time": pos["entry_time"],
                            "cost": new_cost,
                            "impact": pos["impact"] + step_impact,
                        }
                    elif abs(target_qty) < abs(current_qty):
                        closed_qty = current_qty - target_qty
                        pnl_raw = direction * (price - pos["entry_price"]) * abs(closed_qty)
                        prop_cost = pos["cost"] * (abs(closed_qty) / abs(current_qty))
                        prop_entry_impact = pos["impact"] * (abs(closed_qty) / abs(current_qty))
                        exit_cost = abs(closed_qty) * price * cost_model.total_rate
                        trade_impact = prop_entry_impact + step_impact
                        net_pnl = pnl_raw - prop_cost - exit_cost - trade_impact
                        holding_days = (date - pos["entry_time"]).days
                        completed_trades.append(
                            CompletedTrade(
                                symbol=symbol,
                                direction=direction,
                                entry_price=pos["entry_price"],
                                exit_price=price,
                                entry_time=pos["entry_time"],
                                exit_time=date,
                                size=abs(closed_qty),
                                pnl=net_pnl,
                                pnl_pct=net_pnl / (abs(closed_qty) * pos["entry_price"]),
                                holding_days=holding_days,
                                impact_dollars=trade_impact,
                            )
                        )
                        if abs(target_qty) < 1e-8:
                            open_positions.pop(symbol, None)
                        else:
                            open_positions[symbol] = {
                                "qty": target_qty,
                                "entry_price": pos["entry_price"],
                                "entry_time": pos["entry_time"],
                                "cost": pos["cost"] - prop_cost,
                                "impact": pos["impact"] - prop_entry_impact,
                            }
                else:
                    delta_abs = abs(delta_weight)
                    if delta_abs > 0:
                        exit_share = abs(w_prev) / delta_abs
                        entry_share = abs(w_target) / delta_abs
                    else:
                        exit_share = 1.0
                        entry_share = 0.0
                    exit_step_impact = step_impact * exit_share
                    entry_step_impact = step_impact * entry_share
                    pnl_raw = direction * (price - pos["entry_price"]) * abs(current_qty)
                    exit_cost_old = abs(current_qty) * price * cost_model.total_rate
                    trade_impact = pos["impact"] + exit_step_impact
                    net_pnl = pnl_raw - pos["cost"] - exit_cost_old - trade_impact
                    holding_days = (date - pos["entry_time"]).days
                    completed_trades.append(
                        CompletedTrade(
                            symbol=symbol,
                            direction=direction,
                            entry_price=pos["entry_price"],
                            exit_price=price,
                            entry_time=pos["entry_time"],
                            exit_time=date,
                            size=abs(current_qty),
                            pnl=net_pnl,
                            pnl_pct=net_pnl / (abs(current_qty) * pos["entry_price"]),
                            holding_days=holding_days,
                            impact_dollars=trade_impact,
                        )
                    )
                    if abs(target_qty) > 1e-8:
                        open_positions[symbol] = {
                            "qty": target_qty,
                            "entry_price": price,
                            "entry_time": date,
                            "cost": abs(target_qty) * price * cost_model.total_rate,
                            "impact": entry_step_impact,
                        }
                    else:
                        open_positions.pop(symbol, None)

    end_date = target_weights.index[-1]
    for symbol, pos in list(open_positions.items()):
        current_qty = pos["qty"]
        direction = 1 if current_qty > 0 else -1
        price = float(prices.loc[end_date, symbol])
        pnl_raw = direction * (price - pos["entry_price"]) * abs(current_qty)
        exit_cost = abs(current_qty) * price * cost_model.total_rate
        trade_impact = pos["impact"]
        net_pnl = pnl_raw - pos["cost"] - exit_cost - trade_impact
        holding_days = (end_date - pos["entry_time"]).days
        completed_trades.append(
            CompletedTrade(
                symbol=symbol,
                direction=direction,
                entry_price=pos["entry_price"],
                exit_price=price,
                entry_time=pos["entry_time"],
                exit_time=end_date,
                size=abs(current_qty),
                pnl=net_pnl,
                pnl_pct=net_pnl / (abs(current_qty) * pos["entry_price"]),
                holding_days=holding_days,
                impact_dollars=trade_impact,
            )
        )
    return completed_trades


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
    slow = _reference_reconstruct_completed_trades(
        prices, weights, equity, cost_model, dollar_volume=dollar_volume,
        capital_base=100000.0,
    )

    assert len(fast) > 20  # the scenario actually produced a rich ledger
    assert len(fast) == len(slow)
    for a, b in zip(fast, slow, strict=True):
        assert a == b  # dataclass equality: every field, every float, same order
