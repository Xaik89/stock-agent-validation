"""Synthetic controls for the research audit and published figures."""

import json
import unittest
from xml.etree import ElementTree

import numpy as np
import pandas as pd

from validation_lab.demo import run
from validation_lab.evidence import review_selection, search_audit
from validation_lab.figures import render_figures
from validation_lab.reconciliation import reconcile_frames


class FeedTests(unittest.TestCase):
    def setUp(self):
        self.feed = pd.DataFrame({"symbol": ["A"] * 3, "date": pd.date_range("2021-01-01", periods=3),
                                  "close": [100., 105., 99.]})

    def test_units_vs_bad_print(self):
        other = self.feed.assign(close=self.feed.close / 2).iloc[::-1]
        self.assertFalse(reconcile_frames(self.feed, other)["passed"])
        self.assertTrue(reconcile_frames(self.feed, other, basis="returns")["passed"])
        other.loc[1, "close"] *= 1.1
        self.assertFalse(reconcile_frames(self.feed, other, basis="returns")["passed"])

    def test_full_coverage(self):
        for other in (self.feed.iloc[1:], self.feed.assign(symbol="B")):
            result = reconcile_frames(self.feed, other)
            self.assertFalse(result["passed"])
            self.assertEqual(result["symbols"]["A"]["reason"], "coverage_mismatch")
            json.dumps(result, allow_nan=False)
        one = self.feed.iloc[:1]
        self.assertFalse(reconcile_frames(one, one, basis="returns")["passed"])

    def test_invalid_inputs(self):
        for other in (pd.concat([self.feed] * 2), self.feed.assign(close=np.nan),
                      self.feed.assign(close=np.inf), self.feed.assign(close=0)):
            with self.assertRaises(ValueError):
                reconcile_frames(self.feed, other)
        with self.assertRaises(ValueError):
            reconcile_frames(self.feed, self.feed, tolerance=np.nan)

    def test_no_rounding_at_cutoff(self):
        other = self.feed.copy()
        other.loc[0, "close"] = 100.50000001
        self.assertFalse(reconcile_frames(other, self.feed)["passed"])


class EvidenceTests(unittest.TestCase):
    def test_cross_trial_dispersion(self):
        x = pd.DataFrame({"A": [0., 1., 2.], "B": [0., 1., -1.], "C": [0., -1., -2.]})
        result = search_audit(x.assign(copy=x.A))
        stats = result["deflation"]
        self.assertEqual(stats["n_trials"], 3)
        self.assertEqual(result["duplicates_removed"], 1)
        self.assertEqual(result["winner_in_sample"], "A")
        self.assertAlmostEqual(stats["cross_trial_sharpe_std"], np.sqrt(252 * 3 / 2))
        self.assertGreater(stats["expected_max_sharpe"], 0)
        for bad in (x.assign(C=0), x.assign(C=x.A), x.assign(A=np.nan), x.iloc[::-1]):
            with self.assertRaises(ValueError):
                search_audit(bad)

    def test_missing_evidence_is_distinct_from_rejection(self):
        selection = {"folds": [dict(fold=i, n_bars=120, sharpe=1.) for i in range(1, 6)]}
        pbo = {"pbo": 0.3, "n_combinations": 70}
        self.assertEqual(review_selection(selection, pbo)["status"], "needs_fresh_holdout")
        invalid = dict(pbo, pbo=1., error="invalid panel")
        self.assertEqual(review_selection(selection, invalid)["status"], "insufficient_evidence")
        self.assertEqual(review_selection({}, pbo)["status"], "insufficient_evidence")
        self.assertEqual(review_selection(selection, dict(pbo, pbo=0.5))["status"], "reject")

    def test_seeded_replay(self):
        report, tables = run(seed=17)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["retrospective_screen"]["reasons"],
                         ["nonpositive_median_test_sharpe"])
        self.assertEqual(report["search_audit"]["winner_in_sample"], "book_2")
        self.assertAlmostEqual(report["search_audit"]["deflation"]["observed_sharpe"],
                               0.478845, places=5)
        self.assertEqual({k for k, v in report["feed_controls"].items() if v["passed"]},
                         {"scaled_returns"})
        figs = render_figures(report, tables)
        self.assertEqual(set(figs), {"uncertainty.svg", "sensitivity.svg", "search.svg"})
        for text in figs.values():
            self.assertTrue(ElementTree.fromstring(text).tag.endswith("}svg"))
            self.assertNotIn("nan", text.lower())
