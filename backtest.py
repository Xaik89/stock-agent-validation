"""Offline validation experiment. Output a deterministic JSON report."""

import json
from statistics import mean

from splits import assert_no_leakage, walk_forward
from vintages import release_as_of, audit_versions, fixture


def fit(features, labels, train):
    """Learn whether to follow or invert a binary signal on the train slice."""
    alignment = sum(features[i] * labels[i] for i in train)
    return 1 if alignment >= 0 else -1


def score(features, labels, folds, embargo):
    """Predict the direction of the next move. Refit once per test block."""
    if len(features) != len(labels):
        raise ValueError("feature and target lengths differ")
    correct = 0
    count = 0
    blocks = []
    for fold in folds:
        assert_no_leakage(fold, horizon=1, embargo=embargo)
        orientation = fit(features, labels, fold.train)
        hits = sum(orientation * features[t] == labels[t] for t in fold.test)
        blocks.append({"start": fold.test.start, "stop": fold.test.stop,
                       "last_train_label_at": fold.train[-1] + 1, "correct": hits})
        correct += hits
        count += len(fold.test)
    return {"cases": count, "correct": correct, "accuracy": round(correct / count, 6),
            "blocks": blocks}


def experiment(seed=17):
    releases, labels = fixture(seed=seed)
    embargo = 2
    n = len(labels)
    folds = walk_forward(n, min_train=120, test_size=60, horizon=1, embargo=embargo)
    source = tuple(release_as_of(releases, t, t) for t in range(n))
    clean = audit_versions(releases, source)
    valid = score(clean, labels, folds, embargo)

    # Negative control only. This intentionally uses observations from the future.
    revised = tuple(release_as_of(releases, t, n + 1) for t in range(n))
    final = tuple(row.signal for row in revised)
    try:
        audit_versions(releases, revised)
    except ValueError as error:
        rejected = str(error)
    else:
        raise RuntimeError("the contaminated control escaped the audit")

    return {
        "seed": seed, "horizon": 1, "embargo": embargo,
        "historical": valid,
        "always_up_accuracy": round(mean(labels[i] == 1 for f in folds for i in f.test), 6),
        "invalid_control": {
            "reason": rejected,
            "revised_rows": sum(x != y for x, y in zip(clean, final)),
            "diagnostic_only": score(final, labels, folds, embargo),
        },
    }


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2, sort_keys=True))
