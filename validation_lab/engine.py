from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from validation_lab.capacity import estimate_capacity
from validation_lab.costs import CostModel
from validation_lab.lookahead import assert_no_lookahead
from validation_lab.metrics import (
    calculate_metrics,
    trade_economics_from_frame,
)
from validation_lab.validation import (
    CompletedTrade,
    ExecutionModel,
    reconstruct_completed_trades,
    run_validation,
)
from validation_lab.validation_extras import (
    ValidationExtrasConfig,
    compute_validation_extras,
)
from validation_lab.walkforward import (
    WalkForwardConfig,
    cpcv_paths,
    walk_forward_folds,
)


@dataclass(frozen=True)
class BacktestResult:
    metrics: dict[str, float | None]
    equity: pd.DataFrame
    trades: pd.DataFrame
    validation: dict[str, Any] | None = None
    validation_extras: dict[str, Any] | None = None
    walk_forward: dict[str, Any] | None = None
    benchmark_equity: pd.DataFrame | None = None
    completed_trades: pd.DataFrame | None = None


def run_weight_backtest(
    close: pd.DataFrame,
    target_weights: pd.DataFrame,
    benchmark_symbol: str | None,
    initial_cash: float,
    cost_model: CostModel,
    n_trials: int = 1,
    risk_free_rate: float = 0.0,
    financing_rate_annual: float = 0.0,
    periods_per_year: int = 252,
    execution_lag: int = 0,
    dollar_volume: pd.DataFrame | None = None,
    open_prices: pd.DataFrame | None = None,
    fill_timing: str = "close",
    validation_n_permutations: int = 500,
    validation_seed: int = 42,
    validation_extras_config: ValidationExtrasConfig | None = None,
    walk_forward_config: WalkForwardConfig | None = None,
    rates_close: pd.Series | None = None,
    spy_close: pd.Series | None = None,
    qqq_close: pd.Series | None = None,
    factor_returns: pd.DataFrame | None = None,
    force_flat_at_bar_end: bool = False,
) -> BacktestResult:
    if close.empty:
        raise ValueError("Close price frame is empty")
    if target_weights.empty:
        raise ValueError("Target weights frame is empty")
    if execution_lag < 0:
        raise ValueError("execution_lag must be non-negative")
    if financing_rate_annual < 0:
        raise ValueError("financing_rate_annual must be non-negative")
    if periods_per_year < 1:
        raise ValueError("periods_per_year must be positive")
    if validation_n_permutations < 1:
        raise ValueError("validation_n_permutations must be positive")
    if fill_timing not in {"close", "next_open"}:
        raise ValueError("fill_timing must be 'close' or 'next_open'")
    if fill_timing == "next_open" and open_prices is None:
        raise ValueError("fill_timing='next_open' requires open_prices")
    if force_flat_at_bar_end and fill_timing != "close":
        raise ValueError("force_flat_at_bar_end currently requires fill_timing='close'")

    assert_no_lookahead(close, target_weights)
    if not np.isfinite(initial_cash) or initial_cash <= 0:
        raise ValueError("initial_cash must be finite and positive")
    if not target_weights.columns.is_unique or not close.columns.is_unique:
        raise ValueError("duplicate symbols")
    if not np.isfinite(target_weights.to_numpy(dtype=float)).all():
        raise ValueError("target weights must be finite")
    target_weights = target_weights.reindex(close.index).fillna(0.0)
    traded_symbols = list(target_weights.columns)
    missing = [symbol for symbol in traded_symbols if symbol not in close.columns]
    if missing:
        raise ValueError(f"Missing close prices for traded symbols: {missing}")

    prices = close[traded_symbols].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("traded close prices must be finite and positive")
    effective_weights = target_weights

    # Delayed-fill stress: hold the decided book `execution_lag` extra bars before it
    # earns returns or incurs turnover. execution_lag=0 keeps the baseline timing.
    applied_weights = (
        effective_weights.shift(execution_lag).fillna(0.0)
        if execution_lag
        else effective_weights
    )

    held = applied_weights.shift(1).fillna(0.0)
    if fill_timing == "next_open":
        # Decide on close[T-1], fill at open[T]: the freshly filled book earns only
        # open[T]->close[T] on its first day, forgoing the close[T-1]->open[T] overnight
        # gap, which the carried book (decided one bar earlier) earns instead.
        assert open_prices is not None
        open_df = open_prices.reindex(index=close.index, columns=traded_symbols)
        if not np.isfinite(open_df.to_numpy(dtype=float)).all() or (open_df <= 0).any().any():
            raise ValueError("next_open requires a positive open for each traded bar")
        prev_close = close[traded_symbols].shift(1)
        overnight_ret = (open_df / prev_close - 1.0).fillna(0.0)
        intraday_ret = (close[traded_symbols] / open_df - 1.0).fillna(0.0)
        held_overnight = applied_weights.shift(2).fillna(0.0)
        overnight_return = (held_overnight * overnight_ret).sum(axis=1)
        new_book_signal_to_fill_gap = (held * overnight_ret).sum(axis=1)
        post_fill_intraday_return = (held * intraday_ret).sum(axis=1)
        gross_return = overnight_return + post_fill_intraday_return
        fill_delta = held - held_overnight
        trade_weights = held
        trade_prices = open_df
        return_legs = [(held_overnight, overnight_ret), (held, intraday_ret)]
    else:
        asset_returns = close[traded_symbols].pct_change().fillna(0.0)
        gross_return = (held * asset_returns).sum(axis=1)
        fill_delta = 2.0 * held if force_flat_at_bar_end else applied_weights - held
        trade_weights = held if force_flat_at_bar_end else applied_weights
        trade_prices = close
        return_legs = [(held, asset_returns)]

    turnover = fill_delta.abs().sum(axis=1)
    exposure = held.abs().sum(axis=1)
    impact_return = _impact_cost(
        fill_delta, dollar_volume, cost_model, initial_cash, close.index, traded_symbols
    )
    trading_cost_return = turnover * cost_model.total_rate + impact_return
    # Financing drag on the leveraged book: the fraction of gross exposure above 1x is
    # funded at ``financing_rate_annual`` (broker margin / borrow rate). Converted to a
    # per-bar rate via ``periods_per_year`` so the same annual rate is correct for daily
    # bars (252) or intraday bars (e.g. ~1638 for hourly US equities). Like trading cost,
    # it is a deterministic per-bar drag that does not depend on which returns follow.
    financing_period = financing_rate_annual / periods_per_year
    financing_return = (exposure - 1.0).clip(lower=0.0) * financing_period
    cost_return = trading_cost_return + financing_return
    net_return = gross_return - cost_return
    equity_values = initial_cash * (1.0 + net_return).cumprod()

    equity = pd.DataFrame(
        {
            "gross_return": gross_return,
            "net_return": net_return,
            "cost_return": cost_return,
            "trading_cost_return": trading_cost_return,
            "financing_return": financing_return,
            "turnover": turnover,
            "exposure": exposure,
            "equity": equity_values,
        },
        index=close.index,
    )
    if fill_timing == "next_open":
        equity["carried_book_overnight_return"] = overnight_return
        equity["new_book_signal_to_fill_gap"] = new_book_signal_to_fill_gap
        equity["post_fill_intraday_return"] = post_fill_intraday_return
    equity.index.name = "date"

    trades = _build_trades(
        trade_prices, trade_weights, equity, cost_model, dollar_volume, initial_cash,
        round_trip=force_flat_at_bar_end,
    )
    benchmark_close = close[benchmark_symbol] if benchmark_symbol in close.columns else None
    # SPY and QQQ are universal yardsticks: prefer an explicitly supplied reference
    # series (loaded independently of the traded universe) and fall back to the
    # universe column when present. This keeps both columns real even when the run's
    # benchmark is QQQ and SPY is therefore absent from the traded universe.
    if qqq_close is None and "QQQ" in close.columns:
        qqq_close = close["QQQ"]
    if spy_close is None and "SPY" in close.columns:
        spy_close = close["SPY"]
    metrics = calculate_metrics(
        equity,
        benchmark_close=benchmark_close,
        qqq_close=qqq_close,
        spy_close=spy_close,
        periods_per_year=periods_per_year,
        risk_free_rate=risk_free_rate,
    )
    if dollar_volume is not None:
        metrics.update(estimate_capacity(trade_weights, equity, dollar_volume,
                                         traded_weights=fill_delta.abs(), initial_cash=initial_cash))
    benchmark_equity = _benchmark_equity_frame(
        benchmark_close,
        equity.index,
        initial_cash=initial_cash,
        benchmark_symbol=benchmark_symbol,
    )

    flat_completed_trades = None
    if force_flat_at_bar_end:
        flat_completed_trades = _flat_bar_completed_trades(
            prices=trade_prices,
            held_weights=held,
            asset_returns=asset_returns,
            equity=equity,
            cost_model=cost_model,
            dollar_volume=dollar_volume,
            capital_base=float(initial_cash),
        )

    reconstructed = (
        flat_completed_trades
        if flat_completed_trades is not None
        else reconstruct_completed_trades(
            trade_prices,
            trade_weights,
            equity,
            cost_model,
            dollar_volume=dollar_volume,
            capital_base=float(initial_cash),
            closing_prices=close if fill_timing == "next_open" else None,
        )
    )
    execution_model = ExecutionModel(
        return_legs=return_legs,
        cost_return=cost_return,
        trade_prices=trade_prices,
        trade_weights=trade_weights,
        cost_model=cost_model,
        traded_symbols=traded_symbols,
        dollar_volume=dollar_volume,
        capital_base=float(initial_cash),
        completed_trades=reconstructed,
        turnover=turnover,
        financing_return=financing_return,
        risk_free_rate=risk_free_rate,
    )
    completed_trades = _completed_trades_frame(reconstructed)
    metrics.update(trade_economics_from_frame(completed_trades))

    validation = run_validation(
        model=execution_model,
        equity=equity["equity"],
        equity_df=equity,
        initial_capital=initial_cash,
        bars_per_year=periods_per_year,
        n_trials=n_trials,
        n_permutations=validation_n_permutations,
        seed=validation_seed,
    )

    extras: dict[str, Any] | None = None
    if validation_extras_config is not None and validation_extras_config.enabled:
        universe_close = close[traded_symbols] if traded_symbols else None
        extras_report = compute_validation_extras(
            execution_model=execution_model,
            equity_curve=equity["equity"],
            net_returns=net_return,
            benchmark_close=benchmark_close,
            rates_close=rates_close,
            universe_close=universe_close,
            factor_returns=factor_returns,
            risk_free_rate=risk_free_rate,
            block_size=validation_extras_config.block_size,
            label_horizon=validation_extras_config.label_horizon,
            embargo=validation_extras_config.embargo,
            permutation_seeds=tuple(validation_extras_config.permutation_seeds),
            permutation_n=validation_extras_config.permutation_n,
            cost_fragility_threshold=validation_extras_config.cost_fragility_threshold,
            primary_metric=validation_extras_config.primary_metric,
            bars_per_year=periods_per_year,
            family_include_equal_weight=validation_extras_config.family_include_equal_weight,
            measured_cost_bound_bps=validation_extras_config.measured_cost_bound_bps,
            measured_cost_evidence=validation_extras_config.measured_cost_evidence,
        )
        extras = extras_report.to_dict()

    walk_forward: dict[str, Any] | None = None
    if walk_forward_config is not None and walk_forward_config.enabled:
        # Per-bar SPY excess keeps the "still beats SPY" axis inside each fold/path.
        spy_excess: pd.Series | None = None
        if spy_close is not None:
            spy_ret = spy_close.reindex(equity.index).pct_change().fillna(0.0)
            spy_excess = equity["net_return"] - spy_ret
        walk_forward = {
            "folds": walk_forward_folds(
                equity["net_return"],
                spy_excess,
                n_folds=walk_forward_config.n_folds,
                scheme=walk_forward_config.scheme,
                label_horizon=walk_forward_config.label_horizon,
                embargo=walk_forward_config.embargo,
                bars_per_year=periods_per_year,
            ),
            "cpcv": cpcv_paths(
                equity["net_return"],
                spy_excess,
                n_blocks=walk_forward_config.n_blocks,
                k_test=walk_forward_config.k_test,
                label_horizon=walk_forward_config.label_horizon,
                embargo=walk_forward_config.embargo,
                bars_per_year=periods_per_year,
            ),
        }

    return BacktestResult(
        metrics=metrics,
        equity=equity,
        trades=trades,
        validation=validation,
        validation_extras=extras,
        walk_forward=walk_forward,
        benchmark_equity=benchmark_equity,
        completed_trades=completed_trades,
    )


def _benchmark_equity_frame(
    benchmark_close: pd.Series | None,
    index: pd.Index,
    *,
    initial_cash: float,
    benchmark_symbol: str | None,
) -> pd.DataFrame | None:
    if benchmark_close is None or benchmark_close.empty:
        return None
    aligned = benchmark_close.reindex(index).ffill().dropna()
    if len(aligned) < 2:
        return None
    benchmark_return = aligned.pct_change().fillna(0.0)
    benchmark_equity = initial_cash * (1.0 + benchmark_return).cumprod()
    out = pd.DataFrame(
        {
            "benchmark_symbol": benchmark_symbol or "benchmark",
            "benchmark_return": benchmark_return,
            "benchmark_equity": benchmark_equity,
        },
        index=aligned.index,
    )
    out.index.name = "date"
    return out


def _completed_trades_frame(trades: list[Any]) -> pd.DataFrame:
    """Flatten reconstructed round-trip trades into a per-symbol ledger frame."""
    columns = [
        "symbol",
        "direction",
        "entry_time",
        "exit_time",
        "holding_days",
        "entry_price",
        "exit_price",
        "size",
        "pnl",
        "pnl_pct",
        "impact_dollars",
        "marked",
    ]
    rows = [
        {
            "symbol": t.symbol,
            "direction": "long" if t.direction > 0 else "short",
            "entry_time": t.entry_time,
            "exit_time": t.exit_time,
            "holding_days": t.holding_days,
            "entry_price": t.entry_price,
            "exit_price": t.exit_price,
            "size": t.size,
            "pnl": t.pnl,
            "pnl_pct": t.pnl_pct,
            "impact_dollars": t.impact_dollars,
            "marked": t.marked,
        }
        for t in trades
    ]
    return pd.DataFrame(rows, columns=columns)


def _flat_bar_completed_trades(
    *,
    prices: pd.DataFrame,
    held_weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    equity: pd.DataFrame,
    cost_model: CostModel,
    dollar_volume: pd.DataFrame | None,
    capital_base: float,
) -> list[CompletedTrade]:
    """One synthetic round trip for every non-zero bar weight.

    This mode is for return-carrier panels whose bar return already represents a
    same-session entry and exit. Consecutive non-zero weights are separate trades,
    so they pay both sides instead of being netted as an overnight holding.
    """
    previous_prices = prices.shift(1)
    previous_equity = equity["equity"].shift(1).fillna(capital_base)
    rows: list[CompletedTrade] = []
    active = held_weights.stack()
    active = active[active.abs() >= 1e-12]
    for (date, symbol), weight_raw in active.items():
        weight = abs(float(weight_raw))
        entry_price = float(previous_prices.loc[date, symbol])
        exit_price = float(prices.loc[date, symbol])
        if not entry_price > 0.0 or not exit_price > 0.0:
            continue
        prior_equity = float(previous_equity.loc[date])
        notional = weight * prior_equity
        gross_return = float(weight_raw) * float(asset_returns.loc[date, symbol])
        linear_cost_return = 2.0 * weight * cost_model.total_rate
        impact_return = 0.0
        if cost_model.impact_coef > 0.0 and dollar_volume is not None:
            adv = float(dollar_volume.reindex(index=[date], columns=[symbol]).iloc[0, 0])
            if adv > 0.0:
                participation = 2.0 * weight * capital_base / adv
                impact_return = (
                    cost_model.impact_coef * float(np.sqrt(participation)) * 2.0 * weight
                )
        financing = equity.at[date, "financing_return"] * weight / equity.at[date, "exposure"]
        pnl = prior_equity * (gross_return - linear_cost_return - impact_return - financing)
        rows.append(
            CompletedTrade(
                symbol=str(symbol),
                direction=1 if weight_raw > 0.0 else -1,
                entry_price=entry_price,
                exit_price=exit_price,
                entry_time=pd.Timestamp(date),
                exit_time=pd.Timestamp(date),
                size=notional / entry_price,
                pnl=pnl,
                pnl_pct=pnl / notional if notional > 0.0 else 0.0,
                holding_days=0,
                impact_dollars=prior_equity * impact_return,
            )
        )
    return rows


def _impact_cost(
    fill_delta: pd.DataFrame,
    dollar_volume: pd.DataFrame | None,
    cost_model: CostModel,
    capital_base: float,
    index: pd.Index,
    traded_symbols: list[str],
) -> pd.Series:
    """Daily square-root market-impact drag as a fraction of equity.

    Participation is measured against a fixed ``capital_base`` (the initial AUM) so the
    drag is a pure return series independent of the path; this stays conservative for a
    fixed account size and avoids the equity/cost recursion a drifting base would create.
    """
    if cost_model.impact_coef <= 0.0 or dollar_volume is None:
        return pd.Series(0.0, index=index)
    adv = dollar_volume.reindex(index=index, columns=traded_symbols).replace(0.0, np.nan)
    trade_notional = fill_delta.abs() * capital_base
    participation = (trade_notional / adv).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    impact_rate = cost_model.impact_coef * np.sqrt(participation.clip(lower=0.0))
    return (impact_rate * fill_delta.abs()).sum(axis=1)


def _trade_participation(
    delta_weight: float,
    capital_base: float,
    dollar_volume: pd.DataFrame | None,
    date: Any,
    symbol: Any,
) -> float:
    if (
        dollar_volume is None
        or symbol not in dollar_volume.columns
        or date not in dollar_volume.index
    ):
        return 0.0
    adv = float(dollar_volume.loc[date, symbol])
    if not adv > 0.0:
        return 0.0
    return abs(float(delta_weight)) * capital_base / adv


def _build_trades(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    equity: pd.DataFrame,
    cost_model: CostModel,
    dollar_volume: pd.DataFrame | None = None,
    capital_base: float = 0.0,
    *,
    round_trip: bool = False,
) -> pd.DataFrame:
    previous_weights = target_weights * 0 if round_trip else target_weights.shift(1).fillna(0.0)
    entry_prices = prices.shift(1) if round_trip else prices
    delta = target_weights - previous_weights
    rows: list[dict[str, object]] = []
    previous_equity = equity["equity"].shift(1, fill_value=capital_base)

    # Visit only changed positions, retaining date and column order.
    nonzero = delta.stack()
    nonzero = nonzero[nonzero != 0]
    for (date, symbol), delta_weight_raw in nonzero.items():
        delta_weight = float(delta_weight_raw)
        notional = delta_weight * float(previous_equity.loc[date])
        participation = _trade_participation(
            delta_weight * (2 if round_trip else 1), capital_base, dollar_volume, date, symbol
        )
        rows.append(
            {
                "date": date,
                "symbol": symbol,
                "price": float(entry_prices.loc[date, symbol]),
                "previous_weight": float(previous_weights.loc[date, symbol]),
                "target_weight": float(target_weights.loc[date, symbol]),
                "delta_weight": delta_weight,
                "estimated_notional": notional,
                "estimated_cost": cost_model.cost_for_notional(notional, participation),
                "cost_bps": cost_model.total_bps,
                "impact_bps": cost_model.impact_rate(participation) * 10_000.0,
            }
        )

        if round_trip:
            # Match the engine's symmetric entry/exit weight and combined
            # participation bound for a synthetic same-session round trip.
            rows.append({
                **rows[-1], "price": float(prices.loc[date, symbol]),
                "previous_weight": delta_weight, "target_weight": 0.0,
                "delta_weight": -delta_weight, "estimated_notional": -notional,
            })

    return pd.DataFrame(
        rows,
        columns=[
            "date",
            "symbol",
            "price",
            "previous_weight",
            "target_weight",
            "delta_weight",
            "estimated_notional",
            "estimated_cost",
            "cost_bps",
            "impact_bps",
        ],
    )
