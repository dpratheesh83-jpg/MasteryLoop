"""Build time-ordered learner sequences without crossing learner boundaries."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


def build_sequences(
    interactions: Iterable[dict] | pd.DataFrame,
    skill_id: str | None = None,
    max_len: int = 200,
) -> list[dict]:
    """Return one sequence per learner (and optionally per skill).

    Each sequence contains parallel ``items`` and ``corrects`` lists. The last
    ``max_len`` observations are retained, preserving chronological order.
    """
    if isinstance(interactions, pd.DataFrame):
        rows = interactions.to_dict("records")
    else:
        rows = list(interactions)
    required = {"learner_id", "item_id", "correct"}
    if rows and not required <= set(rows[0]):
        raise ValueError(f"interaction rows need {sorted(required)}")
    rows = sorted(
        rows, key=lambda row: (str(row["learner_id"]), row.get("order_id", row.get("shown_at", 0)))
    )
    grouped: dict[tuple, list] = {}
    for row in rows:
        if skill_id is not None and str(row.get("skill_id")) != str(skill_id):
            continue
        key = (str(row["learner_id"]), str(row.get("skill_id", "")))
        grouped.setdefault(key, []).append(row)
    sequences = []
    for (learner_id, row_skill), group in grouped.items():
        group = group[-max_len:]
        sequences.append(
            {
                "learner_id": learner_id,
                "skill_id": row_skill,
                "items": [row["item_id"] for row in group],
                "corrects": [bool(row["correct"]) for row in group],
            }
        )
    return sequences


def encode_item_vocabulary(sequences: list[dict]) -> dict[str, int]:
    """Deterministic zero-based item vocabulary for the SAKT encoder."""
    vocabulary: dict[str, int] = {}
    for sequence in sequences:
        for item in sequence["items"]:
            key = str(item)
            if key not in vocabulary:
                vocabulary[key] = len(vocabulary)
    return vocabulary
