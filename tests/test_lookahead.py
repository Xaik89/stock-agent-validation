from __future__ import annotations

import pandas as pd
import pytest

from validation_lab.lookahead import (
    LookaheadError,
    assert_no_lookahead,
    assert_selection_causal,
)


def _frame(values: list[float], dates: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({"AAA": values}, index=dates)


def test_aligned_weights_pass() -> None:
    dates = pd.date_range("2024-01-02", periods=5, freq="B")
    close = _frame([10.0, 11.0, 12.0, 13.0, 14.0], dates)
    weights = _frame([0.0, 0.0, 1.0, 1.0, 1.0], dates)
    assert_no_lookahead(close, weights)  # no raise


def test_weight_timestamp_without_price_raises() -> None:
    dates = pd.date_range("2024-01-02", periods=4, freq="B")
    close = _frame([10.0, 11.0, 12.0, 13.0], dates)
    extra = dates.append(pd.DatetimeIndex([pd.Timestamp("2024-02-01")]))
    weights = _frame([0.0, 0.0, 1.0, 1.0, 1.0], extra)
    with pytest.raises(LookaheadError):
        assert_no_lookahead(close, weights)


def test_unsorted_weight_index_raises() -> None:
    dates = pd.date_range("2024-01-02", periods=3, freq="B")
    close = _frame([10.0, 11.0, 12.0], dates)
    shuffled = pd.DatetimeIndex([dates[0], dates[2], dates[1]])
    weights = _frame([0.0, 1.0, 1.0], shuffled)
    with pytest.raises(LookaheadError):
        assert_no_lookahead(close, weights)


def test_position_before_lookback_window_raises() -> None:
    dates = pd.date_range("2024-01-02", periods=10, freq="B")
    close = _frame(list(range(10, 20)), dates)
    weights = _frame([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dates)
    with pytest.raises(LookaheadError):
        assert_no_lookahead(close, weights, min_history_bars=5)


def test_position_after_lookback_window_passes() -> None:
    dates = pd.date_range("2024-01-02", periods=10, freq="B")
    close = _frame(list(range(10, 20)), dates)
    weights = _frame([0.0] * 6 + [1.0] * 4, dates)
    assert_no_lookahead(close, weights, min_history_bars=5)  # no raise


def test_selection_window_after_entry_raises() -> None:
    with pytest.raises(LookaheadError, match="closes after the entry bar"):
        assert_selection_causal(4, 2, context="fixture")


def test_selection_window_at_entry_passes() -> None:
    assert_selection_causal(3, 3)
    assert_selection_causal(2, 4)
