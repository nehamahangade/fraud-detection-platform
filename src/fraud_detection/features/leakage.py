"""Guards that make target leakage a hard failure instead of a silent bug."""

from __future__ import annotations

from collections.abc import Iterable

from fraud_detection.data.schema import NON_FEATURE_COLS, TARGET_COL


class LeakageError(ValueError):
    pass


def assert_no_leakage(feature_columns: Iterable[str], extra_forbidden: Iterable[str] = ()) -> None:
    """Raise if any feature is the target, an identifier, or derived from the target by name."""
    forbidden = set(NON_FEATURE_COLS) | set(extra_forbidden)
    cols = list(feature_columns)
    hits = [c for c in cols if c in forbidden]
    # Engineered columns derived from the label (e.g. target encodings) must say so in their
    # name and be produced out-of-fold; a bare reference to the target name is rejected.
    hits += [c for c in cols if TARGET_COL.lower() in c.lower() and c not in hits]
    if hits:
        raise LeakageError(f"forbidden columns in feature set: {sorted(hits)}")


def assert_time_ordered_split(train_max_dt: float, eval_min_dt: float, label: str) -> None:
    """Every evaluation window must start strictly after the training window ends."""
    if eval_min_dt <= train_max_dt:
        raise LeakageError(
            f"{label}: evaluation window starts at DT={eval_min_dt}, "
            f"not after training ends at DT={train_max_dt}"
        )
