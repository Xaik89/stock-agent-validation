from __future__ import annotations

import math

import numpy as np
import pandas as pd


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(drawdown.min())


def drawdown_stats(equity: pd.Series) -> tuple[float, float]:
    """Return (longest underwater stretch in calendar days, fraction of bars underwater)."""
    if equity.empty:
        return 0.0, 0.0
    running_max = equity.cummax()
    underwater = equity < running_max
    time_underwater = float(underwater.mean())
    at_peak = (equity >= running_max).to_numpy()
    last_peak_date: pd.Timestamp | None = None
    max_duration = 0
    for date, peak in zip(equity.index, at_peak, strict=True):
        if peak:
            last_peak_date = date
        elif last_peak_date is not None:
            max_duration = max(max_duration, int((date - last_peak_date).days))
    return float(max_duration), time_underwater


def tail_loss(returns: pd.Series, alpha: float = 0.05) -> tuple[float, float]:
    """Historical (VaR, CVaR) of daily returns at the ``alpha`` tail; both are losses (<=0)."""
    arr = returns.dropna().to_numpy(dtype=float)
    if arr.size == 0:
        return 0.0, 0.0
    var = float(np.quantile(arr, alpha))
    tail = arr[arr <= var]
    cvar = float(tail.mean()) if tail.size else var
    return var, cvar


def monthly_returns(net_returns: pd.Series) -> pd.Series:
    """Compounded net return per calendar month, indexed by month-end timestamp."""
    if net_returns.empty:
        return pd.Series(dtype=float)
    periods = net_returns.index.to_period("M")
    compounded = (1.0 + net_returns).groupby(periods).prod() - 1.0
    compounded.index = compounded.index.to_timestamp(how="end").normalize()
    compounded.index.name = "month"
    return compounded


def annual_returns(net_returns: pd.Series) -> pd.Series:
    """Compounded net return per calendar year, indexed by year."""
    if net_returns.empty:
        return pd.Series(dtype=float)
    periods = net_returns.index.to_period("Y")
    compounded = (1.0 + net_returns).groupby(periods).prod() - 1.0
    compounded.index = compounded.index.astype(str)
    compounded.index.name = "year"
    return compounded


def _rolling_sharpe_min(
    excess_returns: pd.Series, window: int, periods_per_year: int
) -> float:
    if len(excess_returns) < window:
        return 0.0
    roll_mean = excess_returns.rolling(window).mean()
    roll_std = excess_returns.rolling(window).std(ddof=0)
    roll_sharpe = (roll_mean / roll_std) * math.sqrt(periods_per_year)
    roll_sharpe = roll_sharpe.replace([np.inf, -np.inf], np.nan).dropna()
    return float(roll_sharpe.min()) if not roll_sharpe.empty else 0.0


def _benchmark_relative_metrics(
    net_returns: pd.Series,
    benchmark_close: pd.Series,
    equity_index: pd.Index,
    rf_period: float,
    periods_per_year: int,
) -> dict[str, float]:
    """Alpha/beta/IR/tracking error from aligned strategy and benchmark returns."""
    aligned = benchmark_close.reindex(equity_index).ffill()
    benchmark_returns = aligned.pct_change()
    paired = pd.concat(
        {"strategy": net_returns, "benchmark": benchmark_returns}, axis=1
    ).dropna()
    if len(paired) < 2:
        return {"beta": 0.0, "alpha": 0.0, "information_ratio": 0.0, "tracking_error": 0.0}

    strat = paired["strategy"].to_numpy(dtype=float)
    bench = paired["benchmark"].to_numpy(dtype=float)
    active = strat - bench
    active_std = float(np.std(active, ddof=0))
    tracking_error = active_std * math.sqrt(periods_per_year)
    information_ratio = (
        float(active.mean() / active_std * math.sqrt(periods_per_year))
        if active_std > 0
        else 0.0
    )

    bench_var = float(np.var(bench, ddof=0))
    if bench_var > 0:
        beta = float(np.cov(strat, bench, ddof=0)[0, 1] / bench_var)
    else:
        beta = 0.0
    # Jensen's alpha on excess (over risk-free) returns, annualized.
    alpha_period = (strat.mean() - rf_period) - beta * (bench.mean() - rf_period)
    alpha = float(alpha_period * periods_per_year)

    return {
        "beta": beta,
        "alpha": alpha,
        "information_ratio": information_ratio,
        "tracking_error": tracking_error,
    }


def calculate_metrics(
    equity: pd.DataFrame,
    benchmark_close: pd.Series | None = None,
    qqq_close: pd.Series | None = None,
    spy_close: pd.Series | None = None,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> dict[str, float | None]:
    if equity.empty:
        raise ValueError("Cannot calculate metrics for an empty equity curve")

    net_returns = equity["net_return"].astype(float)
    gross_returns = equity["gross_return"].astype(float)
    days = max((equity.index.max() - equity.index.min()).days, 1)
    years = days / 365.25
    ending_equity = float(equity["equity"].iloc[-1])
    starting_equity = float(equity["equity"].iloc[0] / (1.0 + net_returns.iloc[0]))
    profit = ending_equity - starting_equity
    total_net_return = ending_equity / starting_equity - 1.0
    total_gross_return = float((1.0 + gross_returns).prod() - 1.0)
    cagr = (1.0 + total_net_return) ** (1.0 / years) - 1.0 if years > 0 else 0.0

    # Sharpe/Sortino are computed on returns in excess of the per-period risk-free
    # rate, so idle cash is not credited a free positive return.
    rf_period = risk_free_rate / periods_per_year
    excess_returns = net_returns - rf_period
    volatility = float(excess_returns.std(ddof=0))
    sharpe = (
        float(math.sqrt(periods_per_year) * excess_returns.mean() / volatility)
        if volatility > 0
        else 0.0
    )
    downside = excess_returns.clip(upper=0.0)
    downside_deviation = float(np.sqrt(np.mean(np.square(downside))))
    sortino = (
        float(math.sqrt(periods_per_year) * excess_returns.mean() / downside_deviation)
        if downside_deviation > 0
        else 0.0
    )

    max_dd_duration_days, time_underwater = drawdown_stats(equity["equity"])
    var_95, cvar_95 = tail_loss(net_returns)
    monthly = monthly_returns(net_returns)
    rolling_sharpe_min = _rolling_sharpe_min(excess_returns, 63, periods_per_year)

    benchmark_return = 0.0
    relative = {"beta": 0.0, "alpha": 0.0, "information_ratio": 0.0, "tracking_error": 0.0}
    if benchmark_close is not None and not benchmark_close.empty:
        aligned = benchmark_close.reindex(equity.index).ffill().dropna()
        if len(aligned) >= 2:
            benchmark_return = float(aligned.iloc[-1] / aligned.iloc[0] - 1.0)
        relative = _benchmark_relative_metrics(
            net_returns, benchmark_close, equity.index, rf_period, periods_per_year
        )

    # SPY and QQQ are universal yardsticks reported independently of the run's
    # chosen benchmark. Each is only available when a price series is supplied;
    # when absent we leave the field unset rather than defaulting to 0.0, which
    # would otherwise turn the strategy's own return into phantom "excess".
    def _reference_return(series: pd.Series | None) -> float | None:
        if series is None or series.empty:
            return None
        aligned = series.reindex(equity.index).ffill().dropna()
        if len(aligned) < 2:
            return None
        return float(aligned.iloc[-1] / aligned.iloc[0] - 1.0)

    qqq_return = _reference_return(qqq_close)
    spy_return = _reference_return(spy_close)

    return {
        "cagr": float(cagr),
        "sharpe_net": sharpe,
        "sortino_net": sortino,
        "max_drawdown": max_drawdown(equity["equity"]),
        "win_rate": float((net_returns > 0).mean()),
        "turnover": float(equity["turnover"].mean()),
        "exposure": float(equity["exposure"].mean()),
        "gross_return": total_gross_return,
        "net_return": float(total_net_return),
        "starting_equity": starting_equity,
        "ending_equity": ending_equity,
        "profit": profit,
        "benchmark_return": benchmark_return,
        "excess_return": float(total_net_return - benchmark_return),
        "qqq_return": qqq_return,
        "qqq_excess_return": (
            float(total_net_return - qqq_return) if qqq_return is not None else None
        ),
        "spy_return": spy_return,
        "spy_excess_return": (
            float(total_net_return - spy_return) if spy_return is not None else None
        ),
        "alpha": relative["alpha"],
        "beta": relative["beta"],
        "information_ratio": relative["information_ratio"],
        "tracking_error": relative["tracking_error"],
        "risk_free_rate": float(risk_free_rate),
        "avg_cost_return": float(equity["cost_return"].mean()),
        "avg_financing_return": (
            float(equity["financing_return"].mean())
            if "financing_return" in equity.columns
            else 0.0
        ),
        "return_std": float(np.std(net_returns, ddof=0)),
        "max_drawdown_duration_days": max_dd_duration_days,
        "time_underwater_pct": time_underwater,
        "var_95": var_95,
        "cvar_95": cvar_95,
        "best_month": float(monthly.max()) if not monthly.empty else 0.0,
        "worst_month": float(monthly.min()) if not monthly.empty else 0.0,
        "rolling_sharpe_min_63d": rolling_sharpe_min,
    }


# Shared schema for round-trip statistics.
TRADE_ECONOMICS_FIELDS = (
    "n_trades",
    "trade_win_rate",
    "avg_trade_return",
    "avg_trade_win",
    "avg_trade_loss",
    "profit_factor",
    "avg_trade_pnl",
)


def trade_economics(
    returns: list[float], pnls: list[float] | None = None
) -> dict[str, float | int | None]:
    """Per-trade expectancy from a round-trip ledger ("bot-style" stats).

    Distinct from the equity-curve ``win_rate`` (fraction of positive *days*):
    these are per *trade*, the lens for "did we actually run enough trades to
    trust the edge, and what is the average edge per trade".

    ``returns`` are per-trade net returns (fractional, e.g. 0.0093 for +93 bps);
    ``pnls`` are the matching per-trade dollar P&L (optional, for the "cents per
    trade" intuition — note it scales with the run's capital base).
    """
    rets = [r for r in returns if r is not None and math.isfinite(r)]
    n = len(rets)
    if n == 0:
        return {f: None for f in TRADE_ECONOMICS_FIELDS} | {"n_trades": 0}

    wins = [r for r in rets if r > 0]
    losses = [r for r in rets if r <= 0]
    gross_win = sum(wins)
    gross_loss = sum(losses)
    avg_pnl: float | None = None
    if pnls:
        clean_pnl = [p for p in pnls if p is not None and math.isfinite(p)]
        if clean_pnl:
            avg_pnl = sum(clean_pnl) / len(clean_pnl)

    return {
        "n_trades": n,
        "trade_win_rate": len(wins) / n,
        "avg_trade_return": sum(rets) / n,
        "avg_trade_win": (gross_win / len(wins)) if wins else None,
        "avg_trade_loss": (gross_loss / len(losses)) if losses else None,
        # Gross profit / gross loss. None when there are no losing trades (would
        # be +inf, which is not JSON-safe and misleading on a small sample).
        "profit_factor": (gross_win / abs(gross_loss)) if gross_loss < 0 else None,
        "avg_trade_pnl": avg_pnl,
    }


def trade_economics_from_frame(trades: pd.DataFrame | None) -> dict[str, float | int | None]:
    """``trade_economics`` for a completed-trades DataFrame (engine-side)."""
    if trades is None or trades.empty or "pnl_pct" not in trades.columns:
        return {f: None for f in TRADE_ECONOMICS_FIELDS} | {"n_trades": 0}
    returns = pd.to_numeric(trades["pnl_pct"], errors="coerce").tolist()
    pnls = (
        pd.to_numeric(trades["pnl"], errors="coerce").tolist()
        if "pnl" in trades.columns
        else None
    )
    return trade_economics(returns, pnls)
