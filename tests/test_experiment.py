from dataclasses import replace

import pytest

from validation_lab.experiment import LateRelease, fixture, replay, run, snapshot


def test_reference_scores_and_rejected_control():
    result = run(17)
    assert result == run(17)
    assert result["accepted"] == {
        "prior": {"cases": 1800, "correct": 894, "accuracy": 0.496667, "brier": 0.250680},
        "noise": {"cases": 1800, "correct": 888, "accuracy": 0.493333, "brier": 0.252912},
        "signal": {"cases": 1800, "correct": 1450, "accuracy": 0.805556, "brier": 0.156831},
    }
    rejected = result["rejected"]["latest"]
    assert rejected["reason"] == "At tick 0 used release 3"
    assert rejected["diagnostic_only"]["correct"] == 1800


def test_publication_cutoff_and_ambiguous_versions():
    row = fixture()[0]
    first, late = row.releases
    assert snapshot(replace(row, releases=(late, first))) == first
    with pytest.raises(ValueError, match="No observation"):
        snapshot(replace(row, releases=(late,)))
    with pytest.raises(ValueError, match="Ambiguous"):
        snapshot(replace(row, releases=(first, first)))


def test_timestamp_audit_rejects_even_an_unchanged_value():
    rows = fixture()
    early, late = rows[0].releases
    rows[0] = replace(rows[0], releases=(early, replace(late, signal=early.signal)))
    with pytest.raises(LateRelease, match="tick 0"):
        replay(rows, "latest")


def test_training_label_boundary_is_strict():
    rows = fixture()
    assert rows[599].label_at == 601
    rows[599] = replace(rows[599], label_at=602)
    with pytest.raises(ValueError, match="Training label"):
        replay(rows, "signal")


def test_future_mutation_preserves_earlier_predictions():
    rows = fixture(73)
    cutoff = 1050  # Inside the second test block.
    changed = []
    for row in rows:
        releases = tuple(
            replace(r, signal=(1 - r.signal[0], r.signal[1])) if r.published > cutoff else r
            for r in row.releases
        )
        label = 1 - row.label if row.label_at > cutoff else row.label
        changed.append(replace(row, releases=releases, label=label))
    before = replay(rows, "signal")
    after = replay(changed, "signal")
    assert list(before) == list(range(602, 2402))
    assert all(before[t] == after[t] for t in range(602, cutoff + 1))
    assert before[cutoff + 1] != after[cutoff + 1]


def test_freeze_model_until_next_refit():
    rows = fixture()
    changed = [replace(row, label=1 - row.label) if row.tick >= 602 else row for row in rows]
    before = replay(rows, "signal")
    after = replay(changed, "signal")
    assert all(before[t] == after[t] for t in range(602, 902))
    assert before[902] != after[902]
