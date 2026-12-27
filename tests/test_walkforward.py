from __future__ import annotations


import numpy as np
import pandas as pd
import pytest

from validation_lab.walkforward import (
    cpcv_paths,
    expected_n_paths,
    walk_forward_folds,
)


def _series(n: int = 2000, mu: float = 0.0004, sigma: float = 0.01, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.Series(rng.normal(mu, sigma, size=n), index=idx)


def test_walk_forward_folds_count_and_aggregates() -> None:
    net = _series()
    spy_excess = net - _series(seed=1)
    out = walk_forward_folds(net, spy_excess, n_folds=6, embargo=5)
    assert out["n_folds"] == 6
    assert len(out["folds"]) == 6
    # The recent fold is the last fold.
    assert out["recent_fold_sharpe"] == out["folds"][-1]["sharpe"]
    # SPY-excess axis present when spy_excess supplied.
    assert "frac_folds_beat_spy" in out
    assert 0.0 <= out["frac_folds_beat_spy"] <= 1.0


def test_walk_forward_purge_drops_leading_bars() -> None:
    net = _series(n=600)
    purged = walk_forward_folds(net, None, n_folds=5, label_horizon=1, embargo=9)
    plain = walk_forward_folds(net, None, n_folds=5, label_horizon=0, embargo=0)
    # Every fold after the first loses purge=label_horizon+embargo leading bars.
    assert purged["purge_bars"] == 10
    assert purged["folds"][1]["n_bars"] == plain["folds"][1]["n_bars"] - 10


def test_walk_forward_no_spy_axis_when_excess_absent() -> None:
    out = walk_forward_folds(_series(), None, n_folds=4)
    assert "frac_folds_beat_spy" not in out
    assert all("beat_spy" not in f for f in out["folds"])


def test_walk_forward_too_few_bars() -> None:
    short = pd.Series([0.01, 0.02, -0.01], index=pd.bdate_range("2020-01-01", periods=3))
    assert "error" in walk_forward_folds(short, None, n_folds=6)


def test_cpcv_path_count_matches_combinations() -> None:
    net = _series()
    out = cpcv_paths(net, None, n_blocks=8, k_test=2, embargo=5)
    assert out["n_paths"] == expected_n_paths(8, 2) == 28
    assert "sharpe_p5" in out and "frac_paths_positive" in out


@pytest.mark.parametrize("n_blocks,k_test", [(6, 2), (8, 3), (10, 2)])
def test_cpcv_path_count_parametrised(n_blocks: int, k_test: int) -> None:
    out = cpcv_paths(_series(), None, n_blocks=n_blocks, k_test=k_test)
    assert out["n_paths"] == expected_n_paths(n_blocks, k_test)


def test_cpcv_spy_axis_present_with_excess() -> None:
    net = _series()
    out = cpcv_paths(net, net - _series(seed=2), n_blocks=8, k_test=2)
    assert "frac_paths_beat_spy" in out


def test_cpcv_rejects_bad_k() -> None:
    with pytest.raises(ValueError):
        cpcv_paths(_series(), None, n_blocks=5, k_test=5)
