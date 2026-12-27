"""Regime-aware slicing of strategy returns.

A headline Sharpe is the average over every regime the backtest happened to
touch. When the same Sharpe hides a flat bull and a catastrophic bear, the run
card should warn rather than aggregate. These helpers split the equity curve
into bull/bear (by a benchmark's trailing trend), high/low-vol (by a realized
vol percentile), and a rolling rate-stress slice.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _sharpe_annualized(returns: np.ndarray, bars_per_year: int = 252) -> float:
    if len(returns) < 2:
        return 0.0
    std = float(returns.std())
    if std == 0.0:
        return 0.0
    return float(returns.mean() / std * np.sqrt(bars_per_year))


def _max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    peak = equity.cummax()
    dd = (equity - peak) / peak.replace(0.0, np.nan)
    return float(dd.min(skipna=True))


def _slice_stats(
    equity_curve: pd.Series,
    mask: pd.Series,
    *,
    bars_per_year: int,
    label: str,
) -> dict[str, Any]:
    aligned_mask = mask.reindex(equity_curve.index).fillna(False).astype(bool)
    n_bars = int(aligned_mask.sum())
    if n_bars == 0:
        return {
            "label": label,
            "n_bars": n_bars,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "hit_rate": 0.0,
            "total_return": 0.0,
        }
    # Choose one-period returns before compounding, so excluded dates cannot bridge gaps.
    selected = equity_curve.pct_change(fill_method=None)[aligned_mask].dropna()
    sliced_returns = selected.to_numpy(dtype=float)
    sliced_equity = pd.Series(np.r_[1.0, np.cumprod(1.0 + sliced_returns)])
    sharpe = _sharpe_annualized(sliced_returns, bars_per_year)
    hit_rate = float((sliced_returns > 0).mean()) if len(sliced_returns) else 0.0
    total = (
        float(sliced_equity.iloc[-1] / sliced_equity.iloc[0] - 1)
        if sliced_equity.iloc[0] > 0
        else 0.0
    )
    return {
        "label": label,
        "n_bars": n_bars,
        "sharpe": round(sharpe, 4),
        "max_drawdown": round(_max_drawdown(sliced_equity), 4),
        "hit_rate": round(hit_rate, 4),
        "total_return": round(total, 6),
    }


def bull_bear_slices(
    equity_curve: pd.Series,
    benchmark_close: pd.Series,
    *,
    trend_lookback: int = 252,
    bars_per_year: int = 252,
) -> dict[str, Any]:
    """Slice equity by bull (benchmark above its trailing SMA) vs bear regime."""
    trend = benchmark_close.rolling(window=trend_lookback, min_periods=trend_lookback).mean()
    bull = benchmark_close > trend
    bear = ~bull & benchmark_close.notna()
    return {
        "trend_lookback": trend_lookback,
        "bull": _slice_stats(equity_curve, bull, bars_per_year=bars_per_year, label="bull"),
        "bear": _slice_stats(equity_curve, bear, bars_per_year=bars_per_year, label="bear"),
    }


def vol_regime_slices(
    equity_curve: pd.Series,
    benchmark_close: pd.Series,
    *,
    vol_lookback: int = 21,
    upper_percentile: float = 0.66,
    lower_percentile: float = 0.33,
    bars_per_year: int = 252,
) -> dict[str, Any]:
    """Slice equity by realized-vol regime of the benchmark."""
    benchmark_returns = benchmark_close.pct_change()
    rv = benchmark_returns.rolling(window=vol_lookback, min_periods=vol_lookback).std()
    high_threshold = rv.quantile(upper_percentile)
    low_threshold = rv.quantile(lower_percentile)
    high_vol = rv >= high_threshold
    low_vol = rv <= low_threshold
    return {
        "vol_lookback": vol_lookback,
        "low_threshold": round(float(low_threshold), 6) if pd.notna(low_threshold) else None,
        "high_threshold": round(float(high_threshold), 6) if pd.notna(high_threshold) else None,
        "high_vol": _slice_stats(
            equity_curve, high_vol, bars_per_year=bars_per_year, label="high_vol"
        ),
        "low_vol": _slice_stats(
            equity_curve, low_vol, bars_per_year=bars_per_year, label="low_vol"
        ),
    }


def rate_stress_slice(
    equity_curve: pd.Series,
    rate_proxy_close: pd.Series,
    *,
    change_lookback: int = 63,
    stress_quantile: float = 0.10,
    bars_per_year: int = 252,
) -> dict[str, Any]:
    """Slice equity by the bottom-decile bond-proxy regime (sharp drawdowns in
    bond proxies historically coincide with rate stress)."""
    change = rate_proxy_close.pct_change(change_lookback)
    threshold = change.quantile(stress_quantile)
    stressed = change <= threshold
    return {
        "change_lookback": change_lookback,
        "threshold": round(float(threshold), 6) if pd.notna(threshold) else None,
        "stressed": _slice_stats(
            equity_curve, stressed, bars_per_year=bars_per_year, label="rate_stressed"
        ),
    }
