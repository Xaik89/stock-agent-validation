"""Separate exploratory search results from forward evaluation."""

from math import isfinite

import numpy as np
import pandas as pd

from validation_lab.statistics import deflated_sharpe_from_returns


def search_audit(panel: pd.DataFrame) -> dict:
    """Estimate trial dispersion from aligned daily net returns at zero cash rate."""
    if (not panel.columns.is_unique or not panel.index.is_unique
            or panel.index.hasnans or not panel.index.is_monotonic_increasing
            or len(panel) < 3 or not np.isfinite(panel.to_numpy(dtype=float)).all()):
        raise ValueError("Expected aligned finite returns with unique dates and names")
    # Count identical histories once, retaining the first label for reporting.
    trials = panel.T.drop_duplicates().T
    if trials.shape[1] < 3:
        raise ValueError("Need at least three distinct histories")
    vol = trials.std(ddof=0)
    if (vol <= 0).any():
        raise ValueError("Constant series have undefined Sharpe")
    scores = trials.mean() / vol * np.sqrt(252)
    spread = float(scores.std(ddof=1))
    if not isfinite(spread) or spread <= 0:
        raise ValueError("No measurable cross-trial Sharpe dispersion")
    winner = scores.idxmax()
    correction = deflated_sharpe_from_returns(
        trials[winner].to_numpy(), n_trials=len(scores), cross_trial_sharpe_std=spread
    )
    return {
        "winner_in_sample": str(winner),
        "duplicates_removed": panel.shape[1] - len(scores),
        "sharpe_by_trial": {str(k): float(v) for k, v in scores.items()},
        "deflation": correction,
    }


def review_selection(selection: dict, pbo: dict) -> dict:
    """Illustrative retrospective screen for the five-fold demo, never a trade signal."""
    folds = selection.get("folds", [])
    scores = [row.get("sharpe") for row in folds]
    rate = pbo.get("pbo")
    if ("error" in pbo or "error" in selection or len(scores) != 5
            or [row.get("fold") for row in folds] != [1, 2, 3, 4, 5]
            or any(row.get("n_bars") != 120 for row in folds)
            or any(x is None or not isfinite(x) for x in [rate, *scores])
            or not 0 <= rate <= 1 or pbo.get("n_combinations") != 70):
        return {"status": "insufficient_evidence", "reasons": ["incomplete_diagnostics"]}
    reasons = []
    if np.median(scores) <= 0:
        reasons.append("nonpositive_median_test_sharpe")
    if rate >= 0.5:
        reasons.append("bottom_half_in_at_least_half_the_splits")
    return {"status": "reject" if reasons else "needs_fresh_holdout", "reasons": reasons}
