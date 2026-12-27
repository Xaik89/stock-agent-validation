from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from validation_lab.costs import CostModel
from validation_lab.statistics import deflated_sharpe_from_returns


@dataclass(frozen=True)
class CompletedTrade:
    symbol: str
    direction: int  # 1 for long, -1 for short
    entry_price: float
    exit_price: float
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    size: float
    pnl: float
    pnl_pct: float
    holding_days: int
    impact_dollars: float = 0.0  # square-root market-impact charged on entry + exit fills


@dataclass(frozen=True)
class ExecutionModel:
    """The exact execution model a backtest used, replayed by the diagnostics.

    Validation must score the same return basis, fill timing, execution lag, cost
    model, and market impact that the executable backtest did; otherwise a diagnostic
    can look strong while the executable strategy is weaker. The engine builds this
    from the variables it already computed so the two never drift.

    ``return_legs`` is a list of ``(held_book, return_matrix)`` pairs whose elementwise
    product, summed across assets and legs, reproduces the gross per-bar return. A
    close-fill strategy has a single leg ``(held, close_pct_change)``; a next-open-fill
    strategy splits into an overnight leg and an intraday leg so the permutation test
    breaks signal timing against the *same* decomposition the backtest earned.
    ``cost_return`` is the fixed per-bar cost drag (turnover plus market impact) the
    book paid; it does not depend on which returns follow, so it is held constant under
    permutation. ``trade_prices`` are the fill prices (close or next open) and
    ``trade_weights`` the book whose changes define fills, for trade reconstruction.
    """

    return_legs: list[tuple[pd.DataFrame, pd.DataFrame]]
    cost_return: pd.Series
    trade_prices: pd.DataFrame
    trade_weights: pd.DataFrame
    cost_model: CostModel
    traded_symbols: list[str]
    dollar_volume: pd.DataFrame | None = None
    capital_base: float = 0.0
    completed_trades: list[CompletedTrade] | None = None

    @classmethod
    def from_close(
        cls,
        close: pd.DataFrame,
        applied_weights: pd.DataFrame,
        cost_model: CostModel,
    ) -> ExecutionModel:
        """Build the simple close-fill model (flat linear cost, no market impact)."""
        traded = [symbol for symbol in applied_weights.columns if symbol in close.columns]
        weights = applied_weights[traded]
        held = weights.shift(1).fillna(0.0)
        asset_returns = close[traded].pct_change().fillna(0.0)
        turnover = (weights - weights.shift(1).fillna(0.0)).abs().sum(axis=1)
        cost_return = turnover * cost_model.total_rate
        return cls(
            return_legs=[(held, asset_returns)],
            cost_return=cost_return,
            trade_prices=close,
            trade_weights=applied_weights,
            cost_model=cost_model,
            traded_symbols=traded,
        )


def reconstruct_completed_trades(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    equity: pd.DataFrame,
    cost_model: CostModel,
    dollar_volume: pd.DataFrame | None = None,
    capital_base: float = 0.0,
) -> list[CompletedTrade]:
    """Reconstruct completed round-trip trades from target weights and price history.

    Uses an average cost method: tracking open positions per symbol, updating
    average entry price on size increases, and realizing PnL/recording completed trades
    on size decreases.

    When ``dollar_volume`` and ``capital_base`` are provided and the cost model has a
    positive ``impact_coef``, the reconstruction also charges square-root market impact
    on each entry and exit fill using the same formula the portfolio engine applies. The
    per-trade ``impact_dollars`` therefore aggregates the same drag that ``_impact_cost``
    bakes into portfolio returns, so trade-level diagnostics stay in lockstep with the
    audited engine total.
    """
    previous_weights = target_weights.shift(1).fillna(0.0)
    previous_equity = equity["equity"].shift(1).fillna(float(equity["equity"].iloc[0]))

    # Track open positions: symbol -> {qty, entry_price, entry_time, cost, impact}
    open_positions: dict[str, dict[str, Any]] = {}
    completed_trades: list[CompletedTrade] = []

    # Iterate over changed weights only, in stable column order.
    symbols = list(target_weights.columns)
    dates = target_weights.index
    target_arr = target_weights.to_numpy(dtype=float)
    previous_arr = previous_weights.to_numpy(dtype=float)
    price_arr = prices.reindex(index=dates, columns=symbols).to_numpy(dtype=float)
    equity_arr = previous_equity.to_numpy(dtype=float)
    moved_mask = np.abs(target_arr - previous_arr) >= 1e-12

    for i, date in enumerate(dates):
        eq_val = float(equity_arr[i])
        for j in np.nonzero(moved_mask[i])[0]:
            symbol = symbols[j]
            w_target = float(target_arr[i, j])
            w_prev = float(previous_arr[i, j])

            price = float(price_arr[i, j])
            if price <= 0:
                continue

            pos = open_positions.get(symbol)
            current_qty = pos["qty"] if pos is not None else 0.0
            delta_weight = w_target - w_prev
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
                # No open position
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
                # Direction of the position (1 for long, -1 for short)
                direction = 1 if current_qty > 0 else -1

                # Check if we are closing/reducing or increasing
                if (target_qty >= 0 and current_qty >= 0) or (target_qty <= 0 and current_qty <= 0):
                    # Same direction: increase or decrease size
                    if abs(target_qty) > abs(current_qty):
                        # Increase size: update average entry price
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
                        # Reduce size: realize PnL for the closed portion
                        closed_qty = current_qty - target_qty
                        pnl_raw = direction * (price - pos["entry_price"]) * abs(closed_qty)
                        # Estimate proportional commission/costs
                        prop_cost = pos["cost"] * (abs(closed_qty) / abs(current_qty))
                        prop_entry_impact = pos["impact"] * (
                            abs(closed_qty) / abs(current_qty)
                        )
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
                    # Reverse direction: split the engine's single step_impact between
                    # closing the old book (share = |w_prev|/|Δw|) and opening the new
                    # one (share = |w_target|/|Δw|). The two shares sum back to
                    # step_impact so portfolio-level totals stay invariant.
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

                    # Then open the new position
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

    # Clean up open positions at the end of the backtest
    end_date = target_weights.index[-1]
    for symbol, pos in list(open_positions.items()):
        current_qty = pos["qty"]
        direction = 1 if current_qty > 0 else -1
        price = float(prices.loc[end_date, symbol])
        pnl_raw = direction * (price - pos["entry_price"]) * abs(current_qty)
        exit_cost = abs(current_qty) * price * cost_model.total_rate
        # No new fill occurs at the synthetic unwind; only the carried entry impact
        # is realized.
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


def _impact_dollars_at_fill(
    *,
    delta_weight: float,
    capital_base: float,
    cost_model: CostModel,
    dollar_volume: pd.DataFrame | None,
    date: Any,
    symbol: Any,
) -> float:
    """Square-root impact charged on a single fill in dollars.

    Mirrors the per-(date, symbol) contribution of ``engine._impact_cost`` so the
    trade-level ledger sums back to the same total the portfolio path paid.
    """
    if cost_model.impact_coef <= 0.0 or dollar_volume is None or capital_base <= 0.0:
        return 0.0
    if symbol not in dollar_volume.columns or date not in dollar_volume.index:
        return 0.0
    adv = float(dollar_volume.loc[date, symbol])
    if not adv > 0.0:
        return 0.0
    trade_notional = abs(float(delta_weight)) * capital_base
    participation = trade_notional / adv
    if participation <= 0.0:
        return 0.0
    impact_rate = cost_model.impact_coef * float(np.sqrt(participation))
    return impact_rate * abs(float(delta_weight)) * capital_base


def _path_metrics(
    pnls: np.ndarray, initial_capital: float, bars_per_year: int = 252
) -> dict[str, float]:
    """Compute Sharpe and max drawdown from a sequence of trade PnLs.

    ``bars_per_year`` annualizes the per-*trade* return series. Note this is a
    per-trade path statistic, not a per-bar Sharpe: trades are unevenly spaced,
    so this Sharpe is for ranking shuffled paths against the observed one and is
    not expected to equal the headline bar Sharpe.
    """
    equity = initial_capital + np.cumsum(pnls)
    returns = np.diff(equity) / equity[:-1] if len(equity) > 1 else np.array([0.0])
    std = returns.std()
    sharpe = float(returns.mean() / (std + 1e-10) * np.sqrt(bars_per_year))
    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / np.where(peak > 0, peak, 1.0)
    max_dd = float(dd.min())
    return {"sharpe": sharpe, "max_dd": max_dd}


def monte_carlo_test(
    trades: list[CompletedTrade],
    initial_capital: float,
    n_simulations: int = 1000,
    seed: int = 42,
    bars_per_year: int = 252,
) -> dict[str, Any]:
    """Shuffle trade PnL order to test path significance.

    Null hypothesis: the observed Sharpe / max drawdown is no better than
    a random ordering of the same trades. ``bars_per_year`` is forwarded to the
    per-trade path Sharpe so the diagnostic annualizes on the same calendar the
    backtest used (252 for daily, ~1638 for hourly bars).
    """
    if len(trades) < 3:
        return {
            "error": "need at least 3 trades to perform Monte Carlo test",
            "p_value_sharpe": 1.0,
        }

    pnls = np.array([t.pnl for t in trades])
    actual = _path_metrics(pnls, initial_capital, bars_per_year)

    rng = np.random.default_rng(seed)
    sharpe_count = 0
    dd_count = 0
    sim_sharpes = []

    for _ in range(n_simulations):
        shuffled = rng.permutation(pnls)
        sim = _path_metrics(shuffled, initial_capital, bars_per_year)
        sim_sharpes.append(sim["sharpe"])
        if sim["sharpe"] >= actual["sharpe"]:
            sharpe_count += 1
        if sim["max_dd"] >= actual["max_dd"]:  # less negative = "better"
            dd_count += 1

    sim_arr = np.array(sim_sharpes)
    return {
        "actual_sharpe": round(actual["sharpe"], 4),
        "actual_max_dd": round(actual["max_dd"], 4),
        # (count + 1) / (n + 1): the unbiased Phipson & Smyth (2010) estimator —
        # the observed path is itself one realisation under the null, so a p-value
        # can never be exactly 0. Matches permutation_test's convention.
        "p_value_sharpe": round((sharpe_count + 1) / (n_simulations + 1), 4),
        "p_value_max_dd": round((dd_count + 1) / (n_simulations + 1), 4),
        "simulated_sharpe_mean": round(float(sim_arr.mean()), 4),
        "simulated_sharpe_std": round(float(sim_arr.std()), 4),
        "simulated_sharpe_p5": round(float(np.percentile(sim_arr, 5)), 4),
        "simulated_sharpe_p95": round(float(np.percentile(sim_arr, 95)), 4),
        "n_simulations": n_simulations,
        "n_trades": len(trades),
    }


def _sharpe(returns: np.ndarray, bars_per_year: int = 252) -> float:
    std = returns.std()
    return float(returns.mean() / (std + 1e-10) * np.sqrt(bars_per_year))


def _block_row_permutation(
    n_rows: int, block_size: int, rng: np.random.Generator
) -> np.ndarray:
    """Permutation that shuffles the *order* of contiguous row blocks.

    Within each length-``block_size`` block the original row order is preserved,
    so short-horizon autocorrelation survives; only the block ordering is broken.
    Returns a bijective permutation of ``range(n_rows)`` (the last block is short
    when ``n_rows`` is not a multiple of ``block_size``).
    """
    if block_size <= 1:
        return rng.permutation(n_rows)
    blocks = [
        np.arange(start, min(start + block_size, n_rows))
        for start in range(0, n_rows, block_size)
    ]
    order = rng.permutation(len(blocks))
    return np.concatenate([blocks[i] for i in order])


def permutation_test(
    model: ExecutionModel,
    n_permutations: int = 500,
    bars_per_year: int = 252,
    seed: int = 42,
    block_size: int = 1,
) -> dict[str, Any]:
    """Test whether signal *timing* beats random alignment with forward returns.

    Unlike :func:`monte_carlo_test`, which shuffles completed-trade PnLs to probe
    path luck, this permutes the rows of the return matrix to break the link between
    each day's held weights and the return that follows, then recomputes the net-return
    Sharpe. A low p-value means the weight timing captured real edge rather than a lucky
    alignment.

    ``block_size`` controls the null. The default ``1`` is an i.i.d. row shuffle,
    which is permissive for autocorrelated returns (momentum/trend) because it
    destroys serial dependence the strategy may merely be riding. ``block_size > 1``
    shuffles contiguous blocks of rows instead, preserving within-block
    autocorrelation, so it is a more conservative complement: an edge that survives
    the i.i.d. test but dies under the block test was largely an autocorrelation
    artifact.

    The permutation replays the backtest's :class:`ExecutionModel`: the same return
    legs (so next-open overnight/intraday decomposition is preserved), the same held
    books, and the same fixed cost drag (turnover plus market impact). Costs are held
    constant under permutation because they are a property of the book the strategy
    traded, not of which returns happen to follow. Consequently the observed Sharpe
    equals the executable net-return Sharpe rather than a close-only proxy.
    """
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1; got {block_size}")
    if len(model.cost_return) < 5 or not model.traded_symbols:
        return {
            "error": "need at least 5 bars and one traded symbol for permutation test",
            "p_value_sharpe": 1.0,
        }

    cost = model.cost_return.to_numpy(dtype=float)
    books: list[np.ndarray] = []
    rets: list[np.ndarray] = []
    for book, ret in model.return_legs:
        book_np = book.to_numpy(dtype=float)
        ret_np = ret.to_numpy(dtype=float)
        # All-zero columns cannot contribute to a permuted book.
        held_cols = np.nonzero(np.any(book_np != 0.0, axis=0))[0]
        books.append(book_np[:, held_cols])
        rets.append(ret_np[:, held_cols])
    n_rows = cost.shape[0]

    def net_sharpe(perm: np.ndarray | None) -> float:
        gross = np.zeros(n_rows, dtype=float)
        for book_np, ret_np in zip(books, rets, strict=True):
            aligned = ret_np if perm is None else ret_np[perm]
            gross = gross + (book_np * aligned).sum(axis=1)
        return _sharpe(gross - cost, bars_per_year)

    observed = net_sharpe(None)
    rng = np.random.default_rng(seed)
    permuted: list[float] = []
    count = 0
    for _ in range(n_permutations):
        perm = (
            rng.permutation(n_rows)
            if block_size <= 1
            else _block_row_permutation(n_rows, block_size, rng)
        )
        sharpe = net_sharpe(perm)
        permuted.append(sharpe)
        if sharpe >= observed:
            count += 1

    arr = np.array(permuted)
    return {
        "observed_sharpe": round(observed, 4),
        "p_value_sharpe": round((count + 1) / (n_permutations + 1), 4),
        "permuted_sharpe_mean": round(float(arr.mean()), 4),
        "permuted_sharpe_p95": round(float(np.percentile(arr, 95)), 4),
        "n_permutations": n_permutations,
        "block_size": block_size,
    }


def bootstrap_sharpe_ci(
    equity_curve: pd.Series,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    bars_per_year: int = 252,
    seed: int = 42,
) -> dict[str, Any]:
    """Resample daily returns to estimate Sharpe ratio confidence interval."""
    returns = equity_curve.pct_change().dropna().values
    if len(returns) < 5:
        return {"error": "need at least 5 return observations for bootstrap"}

    observed = _sharpe(returns, bars_per_year)

    rng = np.random.default_rng(seed)
    boot_sharpes = []
    for _ in range(n_bootstrap):
        sample = rng.choice(returns, size=len(returns), replace=True)
        boot_sharpes.append(_sharpe(sample, bars_per_year))

    arr = np.array(boot_sharpes)
    alpha = (1 - confidence) / 2
    lower = float(np.percentile(arr, alpha * 100))
    upper = float(np.percentile(arr, (1 - alpha) * 100))
    prob_pos = float(np.mean(arr > 0))

    return {
        "observed_sharpe": round(observed, 4),
        "ci_lower": round(lower, 4),
        "ci_upper": round(upper, 4),
        "median_sharpe": round(float(np.median(arr)), 4),
        "prob_positive": round(prob_pos, 4),
        "confidence": confidence,
        "n_bootstrap": n_bootstrap,
    }


def walk_forward_analysis(
    equity_curve: pd.Series,
    trades: list[CompletedTrade],
    n_windows: int = 5,
    bars_per_year: int = 252,
) -> dict[str, Any]:
    """Split backtest into sequential windows to check performance consistency."""
    if len(equity_curve) < n_windows * 2:
        return {"error": f"need at least {n_windows * 2} bars for {n_windows} windows"}

    indices = equity_curve.index
    window_size = len(indices) // n_windows
    windows: list[dict[str, Any]] = []

    for i in range(n_windows):
        start_idx = i * window_size
        end_idx = (i + 1) * window_size if i < n_windows - 1 else len(indices)
        win_eq = equity_curve.iloc[start_idx:end_idx]
        win_start = indices[start_idx]
        win_end = indices[end_idx - 1]

        # Per-window trades
        win_trades = [
            t for t in trades
            if win_start <= t.entry_time <= win_end
        ]

        # Per-window metrics
        ret = float(win_eq.iloc[-1] / win_eq.iloc[0] - 1) if win_eq.iloc[0] > 0 else 0.0
        win_returns = win_eq.pct_change().dropna().values
        sharpe = _sharpe(win_returns, bars_per_year) if len(win_returns) > 1 else 0.0

        peak = win_eq.cummax()
        dd = (win_eq - peak) / peak.replace(0, 1)
        max_dd = float(dd.min())

        win_pnls = [t.pnl for t in win_trades]
        win_rate = (
            len([p for p in win_pnls if p > 0]) / len(win_pnls)
            if win_pnls else 0.0
        )

        windows.append({
            "window": i + 1,
            "start": str(win_start.date()) if hasattr(win_start, "date") else str(win_start),
            "end": str(win_end.date()) if hasattr(win_end, "date") else str(win_end),
            "return": round(ret, 6),
            "sharpe": round(sharpe, 4),
            "max_dd": round(max_dd, 6),
            "trades": len(win_trades),
            "win_rate": round(win_rate, 4),
        })

    # Consistency metrics
    returns_list: list[float] = [float(w["return"]) for w in windows]
    sharpes_list: list[float] = [float(w["sharpe"]) for w in windows]
    profitable_windows = sum(1 for r in returns_list if r > 0.0)

    return {
        "n_windows": n_windows,
        "windows": windows,
        "profitable_windows": profitable_windows,
        "consistency_rate": round(profitable_windows / n_windows, 4),
        "return_mean": round(float(np.mean(returns_list)), 6),
        "return_std": round(float(np.std(returns_list)), 6),
        "sharpe_mean": round(float(np.mean(sharpes_list)), 4),
        "sharpe_std": round(float(np.std(sharpes_list)), 4),
    }


def _circular_indices(starts: np.ndarray, block_size: int, n: int) -> np.ndarray:
    """Wrap incomplete blocks before truncating the full resample to n rows."""
    return ((starts[:, None] + np.arange(block_size)) % n).ravel()[:n]


def block_bootstrap_sharpe_ci(
    equity_curve: pd.Series,
    *,
    block_size: int,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    bars_per_year: int = 252,
    seed: int = 42,
) -> dict[str, Any]:
    """Circular moving-block bootstrap for serially correlated returns."""
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1; got {block_size}")
    returns = equity_curve.pct_change().dropna().to_numpy(dtype=float)
    if len(returns) < max(block_size * 2, 5):
        return {"error": "need at least 2 blocks worth of return observations"}

    observed = _sharpe(returns, bars_per_year)
    rng = np.random.default_rng(seed)
    n = len(returns)
    n_blocks_needed = (n + block_size - 1) // block_size

    boot_sharpes: list[float] = []
    for _ in range(n_bootstrap):
        starts = rng.integers(0, n, size=n_blocks_needed)
        sample = returns[_circular_indices(starts, block_size, n)]
        boot_sharpes.append(_sharpe(sample, bars_per_year))

    arr = np.array(boot_sharpes)
    alpha = (1 - confidence) / 2
    return {
        "observed_sharpe": round(observed, 4),
        "ci_lower": round(float(np.percentile(arr, alpha * 100)), 4),
        "ci_upper": round(float(np.percentile(arr, (1 - alpha) * 100)), 4),
        "median_sharpe": round(float(np.median(arr)), 4),
        "prob_positive": round(float((arr > 0).mean()), 4),
        "confidence": confidence,
        "block_size": block_size,
        "n_bootstrap": n_bootstrap,
    }


def purged_embargoed_walk_forward(
    equity_curve: pd.Series,
    *,
    n_windows: int = 5,
    label_horizon: int = 1,
    embargo: int = 0,
    bars_per_year: int = 252,
) -> dict[str, Any]:
    """Sequential walk-forward with a *purge* gap of ``label_horizon`` bars at the
    boundary between train/test windows and a further ``embargo`` of out-of-sample
    bars excluded after each test window.

    The split here is OOS-only (no train fit happens inside the engine), so this
    helper measures Sharpe consistency across purged/embargoed *out-of-sample*
    folds rather than a true train/test labelling protocol. It still surfaces
    look-ahead leakage that the plain :func:`walk_forward_analysis` cannot — when
    purging crushes Sharpe, that is your tell.
    """
    if label_horizon < 0 or embargo < 0:
        raise ValueError("label_horizon and embargo must be non-negative")
    n = len(equity_curve)
    if n < n_windows * 2:
        return {"error": f"need at least {n_windows * 2} bars for {n_windows} windows"}

    window_size = n // n_windows
    purge = label_horizon + embargo
    windows: list[dict[str, Any]] = []
    for i in range(n_windows):
        start = i * window_size
        end = (i + 1) * window_size if i < n_windows - 1 else n
        # Drop the first `purge` bars of each window after the very first to
        # decorrelate it from the previous block's label horizon.
        effective_start = start + (purge if i > 0 else 0)
        if effective_start >= end:
            continue
        win_eq = equity_curve.iloc[effective_start:end]
        win_returns = win_eq.pct_change().dropna().to_numpy(dtype=float)
        sharpe = _sharpe(win_returns, bars_per_year) if len(win_returns) > 1 else 0.0
        ret = (
            float(win_eq.iloc[-1] / win_eq.iloc[0] - 1)
            if win_eq.iloc[0] > 0
            else 0.0
        )
        windows.append(
            {
                "window": i + 1,
                "start": str(win_eq.index[0].date())
                if hasattr(win_eq.index[0], "date")
                else str(win_eq.index[0]),
                "end": str(win_eq.index[-1].date())
                if hasattr(win_eq.index[-1], "date")
                else str(win_eq.index[-1]),
                "return": round(ret, 6),
                "sharpe": round(sharpe, 4),
                "n_bars": int(len(win_eq)),
            }
        )

    sharpes = [w["sharpe"] for w in windows]
    profitable = sum(1 for w in windows if w["return"] > 0)
    return {
        "n_windows": len(windows),
        "label_horizon": label_horizon,
        "embargo": embargo,
        "purge_bars": purge,
        "windows": windows,
        "profitable_windows": profitable,
        "consistency_rate": (
            round(profitable / len(windows), 4) if windows else 0.0
        ),
        "sharpe_mean": round(float(np.mean(sharpes)), 4) if sharpes else 0.0,
        "sharpe_std": round(float(np.std(sharpes)), 4) if sharpes else 0.0,
    }


def permutation_test_repeated(
    model: ExecutionModel,
    *,
    seeds: tuple[int, ...] = (42, 1337, 2024, 31415, 271828),
    n_permutations: int = 500,
    bars_per_year: int = 252,
    block_size: int = 1,
) -> dict[str, Any]:
    """Run :func:`permutation_test` under N seeds and report p-value dispersion.

    A single seed's p-value can drift across runs at modest ``n_permutations``;
    if the *min* and *max* p-values straddle 0.05 the gate is fragile and the
    research note should disclose it rather than treat the median as fact.

    ``block_size`` is forwarded to :func:`permutation_test`; pass ``>1`` for the
    autocorrelation-preserving block null.
    """
    if not seeds:
        raise ValueError("seeds must be non-empty")
    p_values: list[float] = []
    observed: float | None = None
    for seed in seeds:
        result = permutation_test(
            model,
            n_permutations=n_permutations,
            bars_per_year=bars_per_year,
            seed=seed,
            block_size=block_size,
        )
        if "error" in result:
            return {"error": result["error"], "seeds_run": p_values}
        observed = result.get("observed_sharpe")
        p_values.append(float(result["p_value_sharpe"]))
    arr = np.array(p_values)
    return {
        "observed_sharpe": observed,
        "p_value_min": round(float(arr.min()), 4),
        "p_value_median": round(float(np.median(arr)), 4),
        "p_value_max": round(float(arr.max()), 4),
        "n_seeds": len(seeds),
        "n_permutations": n_permutations,
        "block_size": block_size,
        "p_values": [round(p, 4) for p in p_values],
    }


def run_validation(
    model: ExecutionModel,
    equity: pd.Series,
    equity_df: pd.DataFrame,
    initial_capital: float,
    bars_per_year: int = 252,
    n_trials: int = 1,
    n_permutations: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute all validation checks and return results dict."""
    trades = (
        model.completed_trades
        if model.completed_trades is not None
        else reconstruct_completed_trades(
            model.trade_prices,
            model.trade_weights,
            equity_df,
            model.cost_model,
            dollar_volume=model.dollar_volume,
            capital_base=model.capital_base or initial_capital,
        )
    )

    results = {
        "monte_carlo": monte_carlo_test(
            trades, initial_capital, seed=seed, bars_per_year=bars_per_year
        ),
        "permutation": permutation_test(
            model,
            n_permutations=n_permutations,
            bars_per_year=bars_per_year,
            seed=seed,
        ),
        "bootstrap": bootstrap_sharpe_ci(equity, bars_per_year=bars_per_year, seed=seed),
        "walk_forward": walk_forward_analysis(equity, trades, bars_per_year=bars_per_year),
    }

    returns_arr = equity.pct_change().dropna().values
    # Keep the single-trial estimate alongside the multiple-testing adjustment.
    results["deflated_sharpe_raw"] = deflated_sharpe_from_returns(
        returns_arr, n_trials=1, annualization_factor=bars_per_year
    )
    if n_trials > 1:
        results["deflated_sharpe"] = deflated_sharpe_from_returns(
            returns_arr, n_trials=n_trials, annualization_factor=bars_per_year
        )

    # Calculate simple stats on completed trades for the summary
    if trades:
        pnls = [t.pnl for t in trades]
        wins = [p for p in pnls if p > 0]
        results["trade_summary"] = {
            "total_trades": len(trades),
            "win_rate": round(len(wins) / len(trades), 4),
            "avg_pnl": round(float(np.mean(pnls)), 2),
            "avg_win": round(float(np.mean(wins)) if wins else 0.0, 2),
            "avg_loss": round(
                float(np.mean([p for p in pnls if p <= 0]))
                if len(wins) < len(trades)
                else 0.0,
                2,
            ),
        }

    return results
