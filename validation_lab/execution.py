"""Latency-aware next-bar fill simulation on supplied quotes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

MIN_LATENCY_MS = 60_000

OrderSide = Literal["buy", "sell"]


@dataclass(frozen=True)
class IntradayExecutionConfig:
    """Conservative marketable-order execution assumptions for minute bars."""

    latency_ms: int = MIN_LATENCY_MS
    slippage_bps: float = 1.5
    timestamp_col: str = "date"
    fill_price_col: str = "open"

    def __post_init__(self) -> None:
        if self.latency_ms < MIN_LATENCY_MS:
            raise ValueError(f"latency_ms must be at least {MIN_LATENCY_MS}")
        if self.slippage_bps < 0:
            raise ValueError("slippage_bps must be non-negative")


@dataclass(frozen=True)
class ExecutionSignal:
    """A signal known at ``timestamp`` that should fill after configured latency."""

    timestamp: pd.Timestamp | str
    symbol: str
    side: OrderSide
    quantity: float

    def __post_init__(self) -> None:
        if self.side not in {"buy", "sell"}:
            raise ValueError("side must be 'buy' or 'sell'")
        if self.quantity <= 0:
            raise ValueError("quantity must be positive")


@dataclass(frozen=True)
class ExecutionFill:
    symbol: str
    side: OrderSide
    quantity: float
    signal_time: pd.Timestamp
    fill_time: pd.Timestamp
    fill_price: float
    base_price: float
    slippage_bps: float
    latency_ms: int


def _as_timestamp(value: pd.Timestamp | str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError("timestamp is NaT")
    return timestamp


def _price_with_slippage(base_price: float, side: OrderSide, slippage_bps: float) -> float:
    if base_price <= 0:
        raise ValueError("fill price must be positive")
    multiplier = 1.0 + slippage_bps / 10_000.0
    if side == "sell":
        multiplier = 1.0 - slippage_bps / 10_000.0
    return base_price * multiplier


def _eligible_bars(
    bars: pd.DataFrame,
    *,
    signal: ExecutionSignal,
    config: IntradayExecutionConfig,
) -> pd.DataFrame:
    required = {config.timestamp_col, config.fill_price_col}
    missing = required.difference(bars.columns)
    if missing:
        raise ValueError(f"bars missing execution columns: {sorted(missing)}")

    frame = bars.copy()
    frame[config.timestamp_col] = pd.to_datetime(frame[config.timestamp_col])
    if "symbol" in frame.columns:
        frame = frame[frame["symbol"].str.upper() == signal.symbol.upper()]
    if frame.empty:
        raise ValueError(f"no bars available for {signal.symbol}")

    signal_time = _as_timestamp(signal.timestamp)
    earliest_fill = signal_time + pd.Timedelta(milliseconds=config.latency_ms)
    frame = frame.sort_values(config.timestamp_col)
    return frame[frame[config.timestamp_col] >= earliest_fill]


def fill_next_bar(
    bars: pd.DataFrame,
    signal: ExecutionSignal,
    config: IntradayExecutionConfig | None = None,
) -> ExecutionFill:
    """Fill one signal at the first bar open after the latency window."""

    config = config or IntradayExecutionConfig()
    eligible = _eligible_bars(bars, signal=signal, config=config)
    if eligible.empty:
        raise ValueError(
            f"no next-bar fill available for {signal.symbol} after {signal.timestamp}"
        )

    row = eligible.iloc[0]
    signal_time = _as_timestamp(signal.timestamp)
    fill_time = _as_timestamp(row[config.timestamp_col])
    if fill_time <= signal_time:
        raise ValueError("execution simulation produced a same-bar or backward fill")

    base_price = float(row[config.fill_price_col])
    return ExecutionFill(
        symbol=signal.symbol.upper(),
        side=signal.side,
        quantity=signal.quantity,
        signal_time=signal_time,
        fill_time=fill_time,
        base_price=base_price,
        fill_price=_price_with_slippage(base_price, signal.side, config.slippage_bps),
        slippage_bps=config.slippage_bps,
        latency_ms=config.latency_ms,
    )


def simulate_next_bar_fills(
    bars: pd.DataFrame,
    signals: list[ExecutionSignal],
    config: IntradayExecutionConfig | None = None,
) -> list[ExecutionFill]:
    """Apply next-bar, latency-aware fills to a sequence of marketable signals."""

    config = config or IntradayExecutionConfig()
    return [fill_next_bar(bars, signal, config) for signal in signals]
