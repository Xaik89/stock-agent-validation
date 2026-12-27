"""Regime diagnostics on fixed returns. These partitions do not refit a model."""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from validation_lab.validation import _sharpe


class WalkForwardConfig(BaseModel):
    """Partition and purge settings for a fixed return series."""
    enabled: bool = True
    n_folds: int = Field(default=6, ge=2)
    scheme: str = Field(default="anchored", pattern="^(anchored|rolling)$")
    n_blocks: int = Field(default=8, ge=2)
    k_test: int = Field(default=2, ge=1)
    label_horizon: int = Field(default=1, ge=0)
    embargo: int = Field(default=5, ge=0)


def _excess_total(excess: np.ndarray) -> float:
    """Compound a per-bar excess-return series into a total excess over the window."""
    if excess.size == 0:
        return 0.0
    return float(np.prod(1.0 + excess) - 1.0)


def walk_forward_folds(
    net_returns: pd.Series,
    spy_excess: pd.Series | None = None,
    *,
    n_folds: int = 6,
    scheme: str = "anchored",
    label_horizon: int = 1,
    embargo: int = 0,
    bars_per_year: int = 252,
) -> dict[str, Any]:
    """Score a strategy across ``n_folds`` sequential, purged/embargoed test folds.

    The net-return series is cut into ``n_folds`` contiguous folds. Every fold
    after the first drops its leading ``label_horizon + embargo`` bars so it does
    not inherit autocorrelation from the prior fold's tail (purge + embargo). Each
    fold reports its annualised Sharpe, total return, and — when ``spy_excess`` is
    supplied — its total excess over SPY and whether it beat SPY.

    The final fold is the most recent regime; its Sharpe is surfaced separately as
    ``recent_fold_sharpe`` because a strategy that only works in the latest window
    (or only used to) is exactly what the user wants visible.
    """
    if scheme not in {"anchored", "rolling"}:
        raise ValueError("scheme must be 'anchored' or 'rolling'")
    if label_horizon < 0 or embargo < 0:
        raise ValueError("label_horizon and embargo must be non-negative")
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")

    rets = net_returns.to_numpy(dtype=float)
    n = rets.size
    if n < n_folds * 2:
        return {"error": f"need at least {n_folds * 2} bars for {n_folds} folds"}

    excess = (
        spy_excess.reindex(net_returns.index).fillna(0.0).to_numpy(dtype=float)
        if spy_excess is not None
        else None
    )
    index = net_returns.index
    fold_size = n // n_folds
    purge = label_horizon + embargo
    folds: list[dict[str, Any]] = []

    for i in range(n_folds):
        start = i * fold_size
        end = (i + 1) * fold_size if i < n_folds - 1 else n
        eff_start = start + (purge if i > 0 else 0)
        if eff_start >= end:
            continue
        fold_rets = rets[eff_start:end]
        sharpe = _sharpe(fold_rets, bars_per_year) if fold_rets.size > 1 else 0.0
        total_return = _excess_total(fold_rets)
        fold: dict[str, Any] = {
            "fold": i + 1,
            "start": _stamp(index[eff_start]),
            "end": _stamp(index[end - 1]),
            "n_bars": int(fold_rets.size),
            "sharpe": round(sharpe, 4),
            "return": round(total_return, 6),
        }
        if excess is not None:
            fold_excess = _excess_total(excess[eff_start:end])
            fold["spy_excess"] = round(fold_excess, 6)
            fold["beat_spy"] = bool(fold_excess > 0.0)
        folds.append(fold)

    sharpes = [f["sharpe"] for f in folds]
    profitable = sum(1 for f in folds if f["return"] > 0)
    report: dict[str, Any] = {
        "scheme": scheme,
        "n_folds": len(folds),
        "label_horizon": label_horizon,
        "embargo": embargo,
        "purge_bars": purge,
        "folds": folds,
        "profitable_folds": profitable,
        "consistency_rate": round(profitable / len(folds), 4) if folds else 0.0,
        "median_sharpe": round(float(np.median(sharpes)), 4) if sharpes else 0.0,
        "sharpe_mean": round(float(np.mean(sharpes)), 4) if sharpes else 0.0,
        "sharpe_std": round(float(np.std(sharpes)), 4) if sharpes else 0.0,
        "recent_fold_sharpe": folds[-1]["sharpe"] if folds else 0.0,
    }
    if excess is not None:
        beats = sum(1 for f in folds if f.get("beat_spy"))
        report["folds_beating_spy"] = beats
        report["frac_folds_beat_spy"] = round(beats / len(folds), 4) if folds else 0.0
    return report


def cpcv_paths(
    net_returns: pd.Series,
    spy_excess: pd.Series | None = None,
    *,
    n_blocks: int = 8,
    k_test: int = 2,
    label_horizon: int = 1,
    embargo: int = 0,
    bars_per_year: int = 252,
) -> dict[str, Any]:
    """Combinatorial Purged CV: distribution of OOS paths over block combinations.

    The series is cut into ``n_blocks`` contiguous blocks. For every way of
    choosing ``k_test`` blocks as a held-out test set (``C(n_blocks, k_test)``
    paths), the chosen blocks are concatenated into a single test path — each
    selected block first purged of its leading ``label_horizon + embargo`` bars to
    decorrelate it from the block immediately preceding it in time. Each path's
    annualised Sharpe and total SPY excess are recorded, yielding a *distribution*
    of out-of-sample outcomes across regime mixes (one path may stack two crash
    blocks, another two bull blocks) instead of a single tail number.

    This is the López de Prado CPCV idea adapted to a stateless, already-scored
    return series; the companion selection-overfit guard is
    :func:`validation_lab.statistics.probability_of_backtest_overfitting`.
    """
    if label_horizon < 0 or embargo < 0:
        raise ValueError("label_horizon and embargo must be non-negative")
    if n_blocks < 2:
        raise ValueError("n_blocks must be at least 2")
    if not 1 <= k_test < n_blocks:
        raise ValueError("k_test must satisfy 1 <= k_test < n_blocks")

    rets = net_returns.to_numpy(dtype=float)
    n = rets.size
    if n < n_blocks * 2:
        return {"error": f"need at least {n_blocks * 2} bars for {n_blocks} blocks"}

    excess = (
        spy_excess.reindex(net_returns.index).fillna(0.0).to_numpy(dtype=float)
        if spy_excess is not None
        else None
    )
    block_size = n // n_blocks
    bounds = [
        (b * block_size, (b + 1) * block_size if b < n_blocks - 1 else n)
        for b in range(n_blocks)
    ]
    purge = label_horizon + embargo

    def block_slice(b: int) -> slice:
        start, end = bounds[b]
        eff_start = start + (purge if b > 0 else 0)
        return slice(min(eff_start, end), end)

    path_sharpes: list[float] = []
    path_excess: list[float] = []
    for combo in combinations(range(n_blocks), k_test):
        segs = [rets[block_slice(b)] for b in combo]
        path = np.concatenate(segs) if segs else np.array([])
        if path.size < 2:
            continue
        path_sharpes.append(_sharpe(path, bars_per_year))
        if excess is not None:
            ex_segs = [excess[block_slice(b)] for b in combo]
            path_excess.append(_excess_total(np.concatenate(ex_segs)))

    if not path_sharpes:
        return {"error": "no CPCV paths had enough bars after purging"}

    arr = np.array(path_sharpes)
    report: dict[str, Any] = {
        "n_blocks": n_blocks,
        "k_test": k_test,
        "label_horizon": label_horizon,
        "embargo": embargo,
        "purge_bars": purge,
        "n_paths": len(path_sharpes),
        "sharpe_median": round(float(np.median(arr)), 4),
        "sharpe_mean": round(float(arr.mean()), 4),
        "sharpe_std": round(float(arr.std()), 4),
        "sharpe_p5": round(float(np.percentile(arr, 5)), 4),
        "sharpe_p95": round(float(np.percentile(arr, 95)), 4),
        "frac_paths_positive": round(float((arr > 0).mean()), 4),
    }
    if path_excess:
        ex_arr = np.array(path_excess)
        report["frac_paths_beat_spy"] = round(float((ex_arr > 0).mean()), 4)
        report["spy_excess_median"] = round(float(np.median(ex_arr)), 6)
    return report


def _stamp(value: Any) -> str:
    return str(value.date()) if hasattr(value, "date") else str(value)


def expected_n_paths(n_blocks: int, k_test: int) -> int:
    """``C(n_blocks, k_test)`` — the number of CPCV test paths, for tests/docs."""
    return math.comb(n_blocks, k_test)
