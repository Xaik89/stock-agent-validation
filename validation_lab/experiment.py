"""Walk-forward probability estimates on synthetic, timestamped observations."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from random import Random
from statistics import mean

from splits import walk_forward


@dataclass(frozen=True)
class Release:
    published: int
    signal: tuple[int, int]
    noise: tuple[int, int]


@dataclass(frozen=True)
class Event:
    tick: int
    releases: tuple[Release, ...]
    label: int
    label_at: int


def fixture(seed=17):
    """Two independent bits interact. A later correction encodes the outcome."""
    rng = Random(seed)

    def bit():
        return int(rng.random() < 0.5)

    rows = []
    for t in range(2402):
        a, b = bit(), bit()
        y = a ^ b ^ int(rng.random() < 0.2)
        noise = (bit(), bit())
        initial = Release(t, (a, b), noise)
        revised = Release(t + 3, (y ^ b, b), noise)
        rows.append(Event(t, (initial, revised), y, t + 2))
    return rows


class LateRelease(ValueError):
    """A selected feature was published after the decision."""


def snapshot(row, *, latest=False):
    """Reconstruct a decision from the recorded publication times."""
    cutoff = float("inf") if latest else row.tick
    versions = [r for r in row.releases if r.published <= cutoff]
    if not versions:
        raise ValueError(f"No observation at tick {row.tick}")
    if len({r.published for r in versions}) != len(versions):
        raise ValueError(f"Ambiguous publication at tick {row.tick}")
    return max(versions, key=lambda r: r.published)


def replay(rows, arm, *, diagnostic=False):
    """Fit a Laplace-smoothed conditional frequency table once per fold."""
    if arm not in ("prior", "noise", "signal", "latest"):
        raise ValueError("Unknown arm")
    if any(row.tick != i for i, row in enumerate(rows)):
        raise ValueError("Expected consecutive ticks starting at zero")

    keys = []
    for row in rows:
        version = snapshot(row, latest=arm == "latest")
        if version.published > row.tick and not diagnostic:
            raise LateRelease(f"At tick {row.tick} used release {version.published}")
        features = version.noise if arm == "noise" else version.signal
        keys.append(() if arm == "prior" else features)

    predictions = {}
    for fold in walk_forward(len(rows), min_train=600, test_size=300, horizon=2):
        if any(rows[i].label_at >= fold.test.start for i in fold.train):
            raise ValueError("Training label unavailable before the first test tick")
        counts = Counter(keys[i] for i in fold.train)
        positives = Counter(keys[i] for i in fold.train if rows[i].label)
        for i in fold.test:
            predictions[i] = (positives[keys[i]] + 1) / (counts[keys[i]] + 2)
    return predictions


def score(rows, predictions):
    hits = sum((p >= 0.5) == rows[i].label for i, p in predictions.items())
    loss = mean((p - rows[i].label) ** 2 for i, p in predictions.items())
    return {
        "cases": len(predictions),
        "correct": hits,
        "accuracy": round(hits / len(predictions), 6),
        "brier": round(loss, 6),
    }


def run(seed=17):
    rows = fixture(seed)
    accepted = {arm: score(rows, replay(rows, arm)) for arm in ("prior", "noise", "signal")}
    try:
        replay(rows, "latest")
    except LateRelease as error:
        reason = str(error)
    else:
        raise RuntimeError("Late-revision control passed the audit")
    return {
        "seed": seed,
        "accepted": accepted,
        "rejected": {
            "latest": {
                "reason": reason,
                "diagnostic_only": score(rows, replay(rows, "latest", diagnostic=True)),
            }
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    print(json.dumps(run(parser.parse_args().seed), indent=2))
