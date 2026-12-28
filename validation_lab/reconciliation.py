"""Compare two long price panels on an explicit, identical symbol/date grid."""

from math import isfinite

import numpy as np
import pandas as pd


def _prices(frame: pd.DataFrame, column: str) -> pd.Series:
    keys = ["symbol", "date"]
    if frame.empty or not frame.columns.is_unique or not {*keys, column} <= set(frame):
        raise ValueError("Need one price column and nonempty symbol/date keys")
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError("Missing or duplicate symbol/date keys")
    if not frame.symbol.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("Symbols must be nonempty strings")
    data = frame[keys + [column]].copy()
    data["date"] = pd.to_datetime(data.date, errors="raise", utc=True)
    if data.date.isna().any() or data.duplicated(keys).any():
        raise ValueError("Missing or duplicate timestamps after conversion")
    prices = data.set_index(keys)[column].astype(float).sort_index()
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Prices must be finite and positive")
    return prices


def reconcile_frames(left: pd.DataFrame, right: pd.DataFrame, *,
                     column: str = "close", basis: str = "levels",
                     tolerance: float = 0.005) -> dict:
    """Check one price field. Returns use absolute percentage-change differences.

    A missing date fails coverage even if the remaining prices agree. The right
    feed supplies the denominator in levels mode. No gaps are forward filled.
    """
    if basis not in {"levels", "returns"} or tolerance < 0 or not isfinite(tolerance):
        raise ValueError("Invalid comparison basis or tolerance")
    if column in {"symbol", "date"}:
        raise ValueError("Expected a price field")
    a, b = _prices(left, column), _prices(right, column)
    rows = {}
    panel = pd.concat([a.rename("a"), b.rename("b")], axis=1).sort_index()
    for symbol, frame in panel.groupby(level="symbol"):
        missing = int(frame.isna().any(axis=1).sum())
        reason = None
        worst = None
        if missing:
            reason = "coverage_mismatch"
        elif basis == "returns" and len(frame) < 2:
            reason = "insufficient_history"
        else:
            if basis == "returns":
                changes = frame.pct_change(fill_method=None).iloc[1:]
                delta = (changes.a - changes.b).abs()
            else:
                delta = (frame.a - frame.b).abs() / frame.b
            if not np.isfinite(delta).all():
                raise ValueError("Non-finite price comparison")
            worst = float(delta.max())
            if worst > tolerance:
                reason = "outside_tolerance"
        rows[symbol] = dict(passed=reason is None, reason=reason, max_delta=worst,
                            unmatched_rows=missing, overlapping_rows=len(frame) - missing)
    return dict(basis=basis, column=column, tolerance=tolerance, symbols=rows,
                passed=all(row["passed"] for row in rows.values()))
