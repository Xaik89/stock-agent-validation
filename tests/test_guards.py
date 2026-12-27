import json
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest

from validation_lab.benchmarks import _beta
from validation_lab.chart import render
from validation_lab.costs import CostModel
from validation_lab.demo import fixture, run
from validation_lab.engine import run_weight_backtest
from validation_lab.lookahead import LookaheadError, assert_no_lookahead
from validation_lab.nested_walkforward import outer_date_folds
from validation_lab.regimes import _slice_stats
from validation_lab.selection import evaluate_selection
from validation_lab.statistics import probability_of_backtest_overfitting
from validation_lab.validation import _circular_indices


def test_block_wraps_before_truncation():
    idx = _circular_indices(np.array([4, 3]), block_size=3, n=5)
    assert idx.tolist() == [4, 0, 1, 3, 4]


def test_excluded_returns_cannot_bridge_selected_dates():
    # Ignore a 100% jump between two selected +10% days.
    curve = pd.Series([100., 110., 220., 242.])
    mask = pd.Series([False, True, False, True])
    result = _slice_stats(curve, mask, bars_per_year=252, label="alternate")
    assert result["total_return"] == pytest.approx(.21)


def test_identity_beta_in_small_sample():
    x = pd.Series([.01, -.02, .03])
    assert _beta(x, x) == pytest.approx(1.)


def test_warmup_longer_than_history():
    panel = pd.DataFrame({"A": [1., 1.]})
    with pytest.raises(LookaheadError):
        assert_no_lookahead(panel, panel, min_history_bars=3)


def test_duplicate_and_unsorted_dates():
    for idx in (["2020-01-01"] * 2, ["2020-01-02", "2020-01-01"]):
        dates = pd.to_datetime(idx)
        with pytest.raises(ValueError):
            outer_date_folds(dates)
        panel = pd.DataFrame({"A": [1., 1.]}, index=dates)
        with pytest.raises(LookaheadError):
            assert_no_lookahead(panel, panel)


def test_missing_open_is_never_filled_with_yesterdays_price():
    close, opening, _, books = fixture()
    opening.iloc[50, 1] = np.nan
    with pytest.raises(ValueError, match="positive open"):
        run_weight_backtest(close, books["book_0"], None, 100., CostModel(),
                            fill_timing="next_open", open_prices=opening)


def test_pbo_tied_candidates_and_nonfinite_values():
    panel = np.ones((81, 3))
    res = probability_of_backtest_overfitting(panel, n_splits=8)
    assert res["logit_median"] == 0 and res["discarded_tail"] == 1
    panel[1, 2] = np.nan
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(panel, n_splits=8)


def test_future_mutation_does_not_change_first_selection():
    idx = pd.bdate_range("2021-01-01", periods=720)
    panel = pd.DataFrame(np.random.default_rng(3).normal(size=(720, 5)), index=idx)
    before = evaluate_selection(panel)["folds"][0]
    panel.iloc[120:] *= -1
    after = evaluate_selection(panel)["folds"][0]
    assert before["candidate"] == after["candidate"]
    assert before["train_sharpe"] == after["train_sharpe"]
    assert after["sharpe"] == -before["sharpe"]


def test_demo_and_accounting():
    report, tables = run()
    json.dumps(report, allow_nan=False)
    eq = tables["equity"]
    np.testing.assert_allclose(eq.gross_return - eq.cost_return, eq.net_return)
    np.testing.assert_allclose(100_000 * (1 + eq.net_return).cumprod(), eq.equity)
    assert report["fixed_book"]["cpcv"]["n_paths"] == 28
    assert report["pbo"]["n_combinations"] == 70
    assert report["selection"]["n_folds"] == 5
    assert report["diagnostics"]["factor_attribution"]["status"] == "ok"
    trips = tables["round_trips"]
    # Long-only fixture. Every scheduled weight reduction realizes one portion.
    reductions = (tables["fills"].delta_weight < 0).sum()
    assert trips.marked.sum() == 4
    assert len(trips) == reductions + trips.marked.sum()
    assert trips.pnl.sum() == pytest.approx(eq.equity.iloc[-1] - 100_000.)
    assert len(tables["fills"]) == 140
    ElementTree.fromstring(render(report["selection"]))
