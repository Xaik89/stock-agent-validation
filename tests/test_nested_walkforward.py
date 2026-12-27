from __future__ import annotations

import numpy as np
import pandas as pd

from validation_lab.nested_walkforward import aggregate_oos_folds, outer_date_folds


def _index(n: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2015-01-01", periods=n)


def test_purge_gap_separates_train_end_from_test_start() -> None:
    idx = _index(600)
    label_horizon, embargo = 1, 5
    purge = label_horizon + embargo
    folds = outer_date_folds(
        idx, n_outer_folds=5, label_horizon=label_horizon, embargo=embargo
    )
    assert folds, "expected outer folds for a 600-bar index"
    for f in folds:
        train_end_pos = idx.get_loc(f.train_end)
        test_start_pos = idx.get_loc(f.test_start)
        # Exactly ``purge`` bars are dropped between train and test.
        assert test_start_pos - train_end_pos - 1 == purge


def test_train_window_never_includes_test_bars() -> None:
    idx = _index(600)
    for f in outer_date_folds(idx, n_outer_folds=5):
        assert f.train_end < f.test_start
        assert f.train_start <= f.train_end


def test_anchored_train_starts_at_first_bar() -> None:
    idx = _index(600)
    folds = outer_date_folds(idx, n_outer_folds=5, scheme="anchored")
    assert all(f.train_start == idx[0] for f in folds)


def test_rolling_train_is_bounded_window() -> None:
    idx = _index(600)
    anchored = outer_date_folds(idx, n_outer_folds=5, scheme="anchored")
    rolling = outer_date_folds(idx, n_outer_folds=5, scheme="rolling")
    # The last rolling fold trains on a strictly shorter window than anchored.
    assert rolling[-1].n_train_bars < anchored[-1].n_train_bars


def test_min_train_bars_waives_short_folds() -> None:
    idx = _index(600)
    full = outer_date_folds(idx, n_outer_folds=5, min_train_bars=1)
    pruned = outer_date_folds(idx, n_outer_folds=5, min_train_bars=200)
    # A high floor drops the earliest (shortest-train) folds.
    assert len(pruned) < len(full)
    assert all(f.n_train_bars >= 200 for f in pruned)


def test_too_short_index_returns_no_folds() -> None:
    assert outer_date_folds(_index(8), n_outer_folds=5) == []


def test_aggregate_shape_with_benchmark() -> None:
    folds = [
        {"fold": 1, "sharpe": 0.4, "beat_spy": True, "n_bars": 100},
        {"fold": 2, "sharpe": -0.1, "beat_spy": False, "n_bars": 100},
        {"fold": 3, "sharpe": 0.8, "beat_spy": True, "n_bars": 100},
    ]
    out = aggregate_oos_folds(folds, has_benchmark=True)
    assert out["nested"] is True
    assert out["n_folds"] == 3
    assert out["median_sharpe"] == 0.4
    assert out["recent_fold_sharpe"] == 0.8
    assert out["frac_folds_beat_spy"] == round(2 / 3, 4)
    assert out["oos_sharpe_p5"] == round(float(np.percentile([0.4, -0.1, 0.8], 5)), 4)


def test_aggregate_without_benchmark_omits_spy_axis() -> None:
    out = aggregate_oos_folds(
        [{"fold": 1, "sharpe": 0.4, "n_bars": 100}], has_benchmark=False
    )
    assert "frac_folds_beat_spy" not in out
    # A single fold cannot define a p5.
    assert out["oos_sharpe_p5"] is None
