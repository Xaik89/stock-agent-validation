from __future__ import annotations

import pandas as pd

_WEIGHT_TOLERANCE = 1e-12


class LookaheadError(ValueError):
    """Raised when target weights appear to use information unavailable at trade time."""


def assert_no_lookahead(
    close: pd.DataFrame,
    target_weights: pd.DataFrame,
    min_history_bars: int = 0,
) -> None:
    """Check index integrity and warm-up, independently of signal construction."""
    for index in (close.index, target_weights.index):
        if index.hasnans or not index.is_unique or not index.is_monotonic_increasing:
            raise LookaheadError("Expected unique, increasing timestamps with no missing dates")
    if min_history_bars < 0:
        raise ValueError("min_history_bars must be non-negative")
    missing = target_weights.index.difference(close.index)
    if len(missing) > 0:
        raise LookaheadError(
            f"{len(missing)} weight timestamps have no matching price bar; "
            f"first offending date: {missing[0]}"
        )

    early = target_weights.loc[target_weights.index.isin(close.index[:min_history_bars])]
    if (early.abs().to_numpy() > _WEIGHT_TOLERANCE).any():
        raise LookaheadError(f"Non-zero weights before {min_history_bars} bars of history")


def assert_selection_causal(
    select_window_bars: int,
    entry_bar: int,
    *,
    context: str = "",
) -> None:
    """At entry bar k's open, only bars 0 through k-1 have closed."""
    if min(select_window_bars, entry_bar) < 0:
        raise ValueError("bar counts must be non-negative")
    if select_window_bars > entry_bar:
        where = f" [{context}]" if context else ""
        raise LookaheadError(
            f"Selection/feature window of {select_window_bars} bars closes after the "
            f"entry bar {entry_bar}{where}: bars {entry_bar}..{select_window_bars - 1} "
            "occur at or after entry, so ranking/selecting on this statistic peeks into "
            "the future. Use a window that closes at or before the entry bar "
            f"(select_window_bars <= {entry_bar}), or enter no earlier than bar "
            f"{select_window_bars}."
        )
