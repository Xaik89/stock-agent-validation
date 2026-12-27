"""Boundary tests and deliberately bad controls for the offline experiment."""

import unittest
from dataclasses import replace

from backtest import experiment, fit, score
from splits import Fold, assert_no_leakage, walk_forward
from vintages import Release, as_of, audit, audit_versions, fixture, historical_features


class WindowTests(unittest.TestCase):
    def test_exact_windows(self):
        folds = walk_forward(11, min_train=4, test_size=3, horizon=2, embargo=1)
        self.assertEqual(
            folds, (Fold(range(4), range(7, 10)), Fold(range(7), range(10, 11)))
        )
        self.assertEqual([i for f in folds for i in f.test], list(range(7, 11)))

    def test_boundary_controls(self):
        for horizon, embargo in [(2, 0), (1, 1), (0, 2), (0, 0)]:
            with self.subTest(horizon=horizon, embargo=embargo):
                test = range(5 + horizon + embargo, 9)
                assert_no_leakage(Fold(range(5), test), horizon=horizon, embargo=embargo)
                with self.assertRaisesRegex(ValueError, "reaches"):
                    assert_no_leakage(Fold(range(6), test), horizon=horizon, embargo=embargo)

    def test_minimum_and_invalid_inputs(self):
        args = dict(n=6, min_train=3, test_size=2, horizon=2)
        self.assertEqual(walk_forward(**args), (Fold(range(3), range(5, 6)),))
        for bad in [dict(n=5), dict(test_size=0), dict(horizon=-1), dict(embargo=True)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                walk_forward(**(args | bad))

    def test_non_chronological_indices(self):
        for rows in [range(0), range(4, 0, -1), range(0, 4, 2), range(-1, 2)]:
            with self.assertRaises(ValueError):
                assert_no_leakage(Fold(rows, range(5, 7)), horizon=1)


class PublicationTests(unittest.TestCase):
    def test_cutoff_is_inclusive_and_order_independent(self):
        rows = [Release(2, 4, -1), Release(2, 2, 1)]
        self.assertEqual(as_of(rows, 2, 3), 1)
        self.assertEqual(as_of(rows[::-1], 2, 4), -1)

    def test_missing_duplicate_or_future_observations_fail(self):
        r = Release(2, 3, 1)
        for rows, cutoff in [([r], 2), ([r, r], 3), ([r], 1), ([Release(2, 1, 1)], 2)]:
            with self.assertRaises(ValueError):
                as_of(rows, 2, cutoff)

    def test_replay_on_truncated_histories(self):
        releases, _ = fixture(48)
        historical = historical_features(releases, 48)
        for t in range(48):
            prefix = [r for r in releases if r.available <= t]
            self.assertEqual(historical[t], as_of(prefix, t, t))

    def test_changing_future_releases_cannot_change_past(self):
        releases, _ = fixture(48)
        changed = [replace(r, signal=-r.signal) if r.available > 20 else r
                   for r in releases]
        self.assertEqual(historical_features(releases, 21), historical_features(changed, 21))

    def test_same_value_published_late_is_still_invalid(self):
        rows = [Release(0, 0, 1), Release(0, 2, 1)]
        self.assertEqual(audit_versions(rows, rows[:1]), (1,))
        with self.assertRaisesRegex(ValueError, "tick 0"):
            audit_versions(rows, rows[1:])

    def test_bad_revision_is_caught(self):
        with self.assertRaisesRegex(ValueError, "tick 0"):
            audit([Release(0, 0, 1), Release(0, 2, -1)], [-1])


class PipelineTests(unittest.TestCase):
    def test_unseen_labels_do_not_change_fit(self):
        self.assertEqual(fit([1, 1, 1], [-1, 1, 1], range(1)), -1)
        self.assertEqual(fit([1, 1, 1], [-1, -1, -1], range(1)), -1)

    def test_contaminated_fold_never_reaches_scoring(self):
        with self.assertRaisesRegex(ValueError, "reaches"):
            score([1] * 5, [1] * 5, [Fold(range(3), range(3, 5))], embargo=0)

    def test_deterministic_result_and_control(self):
        result = experiment()
        self.assertEqual(result, experiment())
        valid = result["historical"]
        invalid = result["invalid_control"]["diagnostic_only"]
        self.assertEqual((valid["cases"], valid["correct"]), (357, 189))
        self.assertEqual((invalid["cases"], invalid["correct"]), (357, 315))
        self.assertEqual(result["always_up_accuracy"], valid["accuracy"])


if __name__ == "__main__":
    unittest.main()
