"""Expanding windows. One labeled example per tick, oldest first."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Fold:
    train: range
    test: range


def _check(**limits):
    for name, (value, minimum) in limits.items():
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")


def assert_no_leakage(fold: Fold, *, horizon: int, embargo: int = 0) -> None:
    """Row i's target becomes known at i + horizon. Check the split only."""
    _check(horizon=(horizon, 0), embargo=(embargo, 0))
    for rows in (fold.train, fold.test):
        if not isinstance(rows, range) or rows.step != 1 or rows.start < 0 or not rows:
            raise ValueError("expected a nonempty contiguous forward range of indices")
    if fold.train[-1] + horizon + embargo >= fold.test[0]:
        raise ValueError("train label or embargo reaches the test window")


def walk_forward(
    n: int, *, min_train: int, test_size: int, horizon: int, embargo: int = 0
) -> tuple[Fold, ...]:
    """n excludes the unlabeled tail. Include a final partial test window."""
    _check(
        n=(n, 1), min_train=(min_train, 1), test_size=(test_size, 1),
        horizon=(horizon, 0), embargo=(embargo, 0),
    )
    gap = horizon + embargo
    if min_train + gap >= n:
        raise ValueError("no test row after training and gap")
    folds = []
    for start in range(min_train + gap, n, test_size):
        fold = Fold(range(start - gap), range(start, min(start + test_size, n)))
        assert_no_leakage(fold, horizon=horizon, embargo=embargo)
        folds.append(fold)
    return tuple(folds)
