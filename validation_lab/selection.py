"""Refit a selector inside each training window on a panel of candidate returns."""

import numpy as np
import pandas as pd

from validation_lab.nested_walkforward import aggregate_oos_folds, outer_date_folds


def evaluate_selection(returns: pd.DataFrame, *, folds=5, horizon=1, embargo=5) -> dict:
    """Select by train Sharpe. Evaluate only the chosen column on the next block.

    Input columns must be self-contained, causally generated net return streams.
    Fold scores do not account for switching costs between candidate accounts.
    """
    if not returns.columns.is_unique or returns.shape[1] < 2:
        raise ValueError("need at least two distinct candidate columns")
    if not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("candidate returns must be finite")
    windows = outer_date_folds(
        returns.index, n_outer_folds=folds, label_horizon=horizon, embargo=embargo
    )
    if len(windows) != folds:
        raise ValueError("not enough history for all requested folds")
    records = []
    for w in windows:
        train = returns.loc[w.train_start:w.train_end]
        scores = train.mean().div(train.std(ddof=1).replace(0, np.nan)) * np.sqrt(252)
        if scores.isna().all():
            raise ValueError("no variable training series")
        winner = scores.idxmax()
        test = returns.loc[w.test_start:w.test_end, winner]
        volatility = test.std(ddof=1)
        if volatility == 0:
            raise ValueError("test Sharpe is undefined for a constant series")
        records.append({
            "fold": w.index, "candidate": str(winner),
            "train_end": w.train_end.date().isoformat(),
            "test_start": w.test_start.date().isoformat(),
            "test_end": w.test_end.date().isoformat(),
            "train_sharpe": round(float(scores[winner]), 4),
            "sharpe": round(float(test.mean() / volatility * np.sqrt(252)), 4),
            "n_bars": len(test),
        })
    return aggregate_oos_folds(records, has_benchmark=False)
