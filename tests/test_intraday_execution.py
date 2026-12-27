from __future__ import annotations

import pandas as pd
import pytest

from validation_lab.execution import (
    ExecutionSignal,
    IntradayExecutionConfig,
    fill_next_bar,
    simulate_next_bar_fills,
)


def _bars() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2026-01-02 09:30:00",
                    "2026-01-02 09:31:00",
                    "2026-01-02 09:32:00",
                ]
            ),
            "symbol": ["SPY", "SPY", "SPY"],
            "open": [100.0, 101.0, 102.0],
            "high": [100.2, 101.2, 102.2],
            "low": [99.8, 100.8, 101.8],
            "close": [100.1, 101.1, 102.1],
            "volume": [1000, 1000, 1000],
        }
    )


def test_fill_next_bar_waits_for_latency_and_charges_buy_slippage() -> None:
    signal = ExecutionSignal(
        timestamp=pd.Timestamp("2026-01-02 09:30:00"),
        symbol="SPY",
        side="buy",
        quantity=10,
    )
    config = IntradayExecutionConfig(latency_ms=60_000, slippage_bps=2.0)

    fill = fill_next_bar(_bars(), signal, config)

    assert fill.fill_time == pd.Timestamp("2026-01-02 09:31:00")
    assert fill.base_price == 101.0
    assert fill.fill_price == pytest.approx(101.0202)
    assert fill.latency_ms == 60_000


def test_fill_next_bar_waits_past_one_bar_when_latency_requires_it() -> None:
    signal = ExecutionSignal(
        timestamp=pd.Timestamp("2026-01-02 09:30:30"),
        symbol="SPY",
        side="buy",
        quantity=10,
    )

    fill = fill_next_bar(_bars(), signal)

    assert fill.fill_time == pd.Timestamp("2026-01-02 09:32:00")
    assert fill.base_price == 102.0


def test_sell_fill_receives_negative_slippage() -> None:
    signal = ExecutionSignal(
        timestamp=pd.Timestamp("2026-01-02 09:30:00"),
        symbol="SPY",
        side="sell",
        quantity=5,
    )
    config = IntradayExecutionConfig(latency_ms=60_000, slippage_bps=2.0)

    fill = simulate_next_bar_fills(_bars(), [signal], config)[0]

    assert fill.fill_price == pytest.approx(100.9798)


def test_fill_next_bar_fails_when_no_later_bar_exists() -> None:
    signal = ExecutionSignal(
        timestamp=pd.Timestamp("2026-01-02 09:32:00"),
        symbol="SPY",
        side="buy",
        quantity=1,
    )

    with pytest.raises(ValueError, match="no next-bar fill available"):
        fill_next_bar(_bars(), signal)
