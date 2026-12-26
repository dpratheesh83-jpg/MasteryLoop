"""Hash-stable learner splits and origin-truncated KT evaluation points.

This module preserves the original team's public helpers while the M2 pipeline
uses the equivalent pandas implementation in ``masteryloop.split``.
"""

from __future__ import annotations

import hashlib

VAL_FRACTION = 0.2


def split_of(learner_id, val_fraction: float = VAL_FRACTION, salt: str = "") -> str:
    """Return a deterministic train/val assignment for one learner."""
    if not 0 <= val_fraction <= 1:
        raise ValueError("val_fraction must be in [0, 1]")
    digest = hashlib.sha1(f"{salt}{learner_id}".encode()).hexdigest()
    return "val" if int(digest[:8], 16) / 0xFFFFFFFF < val_fraction else "train"


def assign(learner_ids, val_fraction: float = VAL_FRACTION, salt: str = "") -> dict:
    return {
        learner_id: split_of(learner_id, val_fraction, salt)
        for learner_id in dict.fromkeys(learner_ids)
    }


def check_no_learner_leak(train_ids, val_ids) -> list[str]:
    train = set(map(str, train_ids))
    validation = set(map(str, val_ids))
    problems = []
    shared = train & validation
    if shared:
        problems.append(f"{len(shared)} learners in both splits: {sorted(shared)[:5]}")
    if not train or not validation:
        problems.append("train or validation split is empty")
    return problems


def truncate_at_origin(sequence, origin: int) -> dict:
    """Return only observations strictly before ``origin`` and its target."""
    if not 0 < origin < len(sequence):
        raise ValueError(f"origin {origin} must be inside the sequence (1..{len(sequence) - 1})")
    return {"history": list(sequence[:origin]), "target": sequence[origin]}


def evaluation_points(sequence, min_history: int = 5, stride: int = 1) -> list[dict]:
    """Create truncated prediction points without looking at future answers."""
    if min_history < 1 or stride < 1:
        raise ValueError("min_history and stride must be positive")
    return [
        truncate_at_origin(sequence, origin) for origin in range(min_history, len(sequence), stride)
    ]


def build_split(interactions, val_fraction: float = VAL_FRACTION, min_history: int = 5) -> dict:
    """Build whole training sequences and truncated validation points.

    The returned ``train_sequences`` mapping is keyed by learner ID, making
    learner overlap directly checkable by callers and tests.
    """
    by_learner: dict[str, list] = {}
    for row in sorted(
        interactions,
        key=lambda row: (
            str(row["learner_id"]),
            row.get("ts", row.get("order_id", row.get("shown_at", 0))),
        ),
    ):
        by_learner.setdefault(str(row["learner_id"]), []).append(row)
    split = assign(by_learner, val_fraction=val_fraction)
    train = {
        learner: sequence for learner, sequence in by_learner.items() if split[learner] == "train"
    }
    validation = {
        learner: sequence for learner, sequence in by_learner.items() if split[learner] == "val"
    }
    problems = check_no_learner_leak(train, validation)
    if problems:
        raise AssertionError("learner leakage: " + "; ".join(problems))
    points = []
    for learner, sequence in validation.items():
        for point in evaluation_points(sequence, min_history):
            points.append({"learner_id": learner, **point})
    return {
        "train_sequences": train,
        "val_points": points,
        "report": {
            "train_learners": len(train),
            "val_learners": len(validation),
            "val_points": len(points),
        },
    }


def split_learner_interactions(
    df,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
):
    """Split a Polars interaction frame into disjoint learner partitions.

    Polars is imported lazily so the pure hash/truncation helpers remain usable
    in minimal installations. The return type matches the input frame family.
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-4:
        raise ValueError("Split ratios must sum to 1.0")
    try:
        import polars as pl
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise ImportError("split_learner_interactions requires Polars") from exc
    if not isinstance(df, pl.DataFrame):
        raise TypeError("expected a polars.DataFrame")
    learners = sorted(df["learner_id"].unique().to_list())
    if len(learners) < 3:
        raise ValueError(f"At least 3 distinct learners are required; found {len(learners)}")
    import numpy as np

    shuffled = np.array(learners)
    np.random.default_rng(seed).shuffle(shuffled)
    n_train = max(1, min(int(round(len(learners) * train_ratio)), len(learners) - 2))
    n_val = max(1, min(int(round(len(learners) * val_ratio)), len(learners) - n_train - 1))
    train_ids = set(shuffled[:n_train])
    val_ids = set(shuffled[n_train : n_train + n_val])
    test_ids = set(shuffled[n_train + n_val :])
    if not (
        train_ids.isdisjoint(val_ids)
        and train_ids.isdisjoint(test_ids)
        and val_ids.isdisjoint(test_ids)
    ):
        raise AssertionError("learner leakage detected")
    train = df.filter(pl.col("learner_id").is_in(train_ids))
    validation = df.filter(pl.col("learner_id").is_in(val_ids))
    test = df.filter(pl.col("learner_id").is_in(test_ids))
    if train.height + validation.height + test.height != df.height:
        raise AssertionError("interaction rows were lost during splitting")
    return train, validation, test
