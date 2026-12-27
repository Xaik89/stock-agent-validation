"""Build chronological outer windows for train-only selection and held-out scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FoldWindow:
    """One outer fold: an in-sample training window and an OOS test window.

    ``train_end`` is separated from ``test_start`` by exactly ``purge_bars``
    (= ``label_horizon + embargo``) trading bars, so labels that straddle the
    boundary cannot leak from train into test. Dates are inclusive bounds on the
    actual trading index (never calendar arithmetic).
    """

    index: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    n_train_bars: int
    n_test_bars: int


def outer_date_folds(
    index: pd.DatetimeIndex,
    *,
    n_outer_folds: int = 5,
    label_horizon: int = 1,
    embargo: int = 5,
    scheme: str = "anchored",
    min_train_bars: int = 60,
) -> list[FoldWindow]:
    """Carve ``n_outer_folds`` purged/embargoed (train, test) windows on dates.

    The index is split into ``n_outer_folds + 1`` contiguous blocks: block 0 is
    the initial training seed and blocks ``1..n_outer_folds`` are successive test
    folds. For test fold ``j`` the training window is everything strictly before
    the fold minus a ``purge = label_horizon + embargo`` gap; for ``scheme
    ="anchored"`` it expands from the first bar, for ``"rolling"`` it spans only
    the immediately preceding block(s) of the same size.

    Folds whose training window has fewer than ``min_train_bars`` bars are
    dropped (returned list is shorter) — the caller waives the corresponding
    axis rather than scoring an unstable inner search.
    """
    if index.hasnans or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("Require unique, increasing dates")
    if min_train_bars < 1:
        raise ValueError("min_train_bars must be positive")
    if scheme not in {"anchored", "rolling"}:
        raise ValueError("scheme must be 'anchored' or 'rolling'")
    if n_outer_folds < 2:
        raise ValueError("n_outer_folds must be at least 2")
    if label_horizon < 0 or embargo < 0:
        raise ValueError("label_horizon and embargo must be non-negative")

    n = len(index)
    n_blocks = n_outer_folds + 1
    if n < n_blocks * 2:
        return []

    purge = label_horizon + embargo
    block = n // n_blocks
    folds: list[FoldWindow] = []

    for j in range(1, n_blocks):
        test_start_pos = j * block
        test_end_pos = (j + 1) * block - 1 if j < n_blocks - 1 else n - 1
        train_end_pos = test_start_pos - purge - 1
        if train_end_pos < 0:
            continue
        if scheme == "anchored":
            train_start_pos = 0
        else:  # rolling: one block of train history before the purge gap
            train_start_pos = max(0, train_end_pos - block + 1)
        n_train = train_end_pos - train_start_pos + 1
        if n_train < min_train_bars:
            continue
        n_test = test_end_pos - test_start_pos + 1
        if n_test < 2:
            continue
        folds.append(
            FoldWindow(
                index=j,
                train_start=index[train_start_pos],
                train_end=index[train_end_pos],
                test_start=index[test_start_pos],
                test_end=index[test_end_pos],
                n_train_bars=int(n_train),
                n_test_bars=int(n_test),
            )
        )
    return folds


def aggregate_oos_folds(
    fold_results: list[dict[str, Any]],
    *,
    has_benchmark: bool,
) -> dict[str, Any]:
    """Aggregate held-out scores after an independent refit in each fold."""
    sharpes = [float(f["sharpe"]) for f in fold_results]
    report: dict[str, Any] = {
        "nested": True,
        "scheme": "nested-refit",
        "n_folds": len(fold_results),
        "folds": fold_results,
        "median_sharpe": round(float(np.median(sharpes)), 4) if sharpes else 0.0,
        "sharpe_mean": round(float(np.mean(sharpes)), 4) if sharpes else 0.0,
        "sharpe_std": round(float(np.std(sharpes)), 4) if sharpes else 0.0,
        "recent_fold_sharpe": round(sharpes[-1], 4) if sharpes else 0.0,
        "oos_sharpe_p5": (
            round(float(np.percentile(sharpes, 5)), 4) if len(sharpes) >= 2 else None
        ),
    }
    if has_benchmark:
        beats = sum(1 for f in fold_results if f.get("beat_spy"))
        report["folds_beating_spy"] = beats
        report["frac_folds_beat_spy"] = (
            round(beats / len(fold_results), 4) if fold_results else 0.0
        )
    return report
