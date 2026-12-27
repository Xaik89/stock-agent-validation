from __future__ import annotations

import numpy as np
import pandas as pd


def _nanmax(frame: pd.DataFrame) -> float:
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).any():
        return 0.0
    return float(np.nanmax(np.where(np.isfinite(values), values, np.nan)))


def estimate_capacity(
    applied_weights: pd.DataFrame,
    equity: pd.DataFrame,
    dollar_volume: pd.DataFrame,
    adv_lookback_days: int = 21,
    participation_cap: float = 0.10,
    *,
    traded_weights: pd.DataFrame | None = None,
    initial_cash: float | None = None,
) -> dict[str, float]:
    """Estimate strategy capacity from per-trade participation in dollar volume.

    For each rebalance the strategy trades ``|delta_weight| * AUM`` dollars of a
    symbol against its trailing average daily dollar volume (ADV). ``adv_participation``
    is the largest participation at the backtest's own AUM; ``capacity_usd`` is the AUM
    at which the most binding trade would consume ``participation_cap`` of ADV.
    """
    traded = list(applied_weights.columns)
    adv = (
        dollar_volume.rolling(adv_lookback_days, min_periods=1)
        .mean()
        .reindex(index=applied_weights.index, columns=traded)
    )
    adv = adv.where(adv > 0)

    previous_weights = applied_weights.shift(1).fillna(0.0)
    delta = (applied_weights - previous_weights).abs()
    if traded_weights is not None:
        delta = traded_weights
    first = float(equity["equity"].iloc[0]) if initial_cash is None else initial_cash
    prev_equity = equity["equity"].shift(1, fill_value=first)

    notional = delta.mul(prev_equity, axis=0)
    participation = notional.div(adv)
    weight_to_adv = delta.div(adv)

    max_participation = _nanmax(participation)
    max_ratio = _nanmax(weight_to_adv)
    capacity_usd = float(participation_cap / max_ratio) if max_ratio > 0 else 0.0

    return {
        "adv_participation": max_participation,
        "capacity_usd": capacity_usd,
        "capacity_participation_cap": float(participation_cap),
    }
