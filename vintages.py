"""Synthetic indicator releases. All times are integer ticks."""

from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Release:
    event: int
    available: int
    signal: int


def fixture(n=480, seed=17):
    """A noisy initial signal and a deliberately contaminated final revision."""
    rng = Random(seed)
    changes = tuple(1 if rng.random() < 0.5 else -1 for _ in range(n))
    releases = []
    for t, direction in enumerate(changes):
        initial = direction if rng.random() < 0.54 else -direction
        releases.append(Release(t, t, initial))
        # A synthetic data vendor revises the field after the outcome.
        revised = direction if rng.random() < 0.90 else -direction
        releases.append(Release(t, t + 2, revised))
    return tuple(releases), changes


def release_as_of(releases, event, cutoff):
    """Latest version of this event actually published by the cutoff."""
    if cutoff < event:
        raise ValueError("event is in the future")
    versions = {}
    for row in releases:
        if row.event != event or row.available > cutoff:
            continue
        if row.available < event or row.available in versions:
            raise ValueError("invalid or ambiguous publication time")
        versions[row.available] = row
    if not versions:
        raise ValueError("no published observation")
    return versions[max(versions)]


def as_of(releases, event, cutoff):
    return release_as_of(releases, event, cutoff).signal


def audit_versions(releases, selected):
    """Audit the source event, publication time and value before extracting signals."""
    for t, row in enumerate(selected):
        if row != release_as_of(releases, t, t):
            raise ValueError(f"wrong publication at tick {t}, observed release {row.available}")
    return tuple(row.signal for row in selected)


def historical_features(releases, n):
    """Materialize each row at its own decision time, including training rows."""
    return tuple(as_of(releases, t, t) for t in range(n))


def audit(releases, features):
    """Value-only diagnostic. Use audit_versions for provenance."""
    for t, signal in enumerate(features):
        if signal != as_of(releases, t, t):
            raise ValueError(f"feature at tick {t} differs from historical replay")
