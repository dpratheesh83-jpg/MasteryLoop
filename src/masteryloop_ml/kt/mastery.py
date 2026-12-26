"""Mastery decay, confidence and prerequisite-aware readiness."""

from __future__ import annotations

import math
from collections.abc import Iterable

MASTERY_THRESHOLD = 0.80
HALF_LIFE_DAYS = 30.0
CONFIDENCE_SATURATION = 20


def decay(estimate: float, days_since: float, half_life_days: float = HALF_LIFE_DAYS) -> float:
    """Decay toward the 0.5 uncertainty prior, never toward zero."""
    if days_since <= 0:
        return float(estimate)
    retained = 0.5 ** (days_since / max(half_life_days, 1e-9))
    return float(0.5 + (float(estimate) - 0.5) * retained)


def validate_dag(edges: Iterable[tuple]) -> list[str]:
    """Return human-readable cycle errors instead of raising for API responses."""
    from masteryloop_common.db.dag import find_cycle

    cycle = find_cycle(list(edges))
    return [] if cycle is None else ["prerequisite cycle: " + " -> ".join(map(str, cycle))]


def is_mastered(
    estimate: float,
    conf: float,
    threshold: float = MASTERY_THRESHOLD,
    min_confidence: float = 0.5,
) -> bool:
    """Both estimate and evidence confidence are required for mastery."""
    return bool(estimate >= threshold and conf >= min_confidence)


def confidence(n_responses: int, saturation: int = CONFIDENCE_SATURATION) -> float:
    return float(1.0 - math.exp(-max(int(n_responses), 0) / max(saturation, 1)))


def readiness(
    skill_id: str,
    prereq_map: dict,
    mastery: dict,
    threshold: float = MASTERY_THRESHOLD,
) -> dict:
    prereqs = [str(value) for value in prereq_map.get(str(skill_id), [])]
    blocking = []
    for prereq in prereqs:
        row = mastery.get(prereq)
        if row is None or not is_mastered(
            row.get("estimate", 0.0), row.get("confidence", 0.0), threshold
        ):
            blocking.append(prereq)
    own = mastery.get(str(skill_id), {})
    own_estimate = own.get("estimate")
    own_confidence = own.get("confidence", 0.0)
    mastered = is_mastered(own_estimate or 0.0, own_confidence, threshold)
    if mastered:
        state = "mastered"
    elif blocking:
        state = "locked"
    elif own_estimate is None:
        state = "unknown"
    else:
        state = "in_progress"
    return {
        "skill_id": str(skill_id),
        "ready": not blocking,
        "ready_to_practise": not blocking,
        "blocking_prerequisites": blocking,
        "estimate": own_estimate,
        "confidence": own_confidence,
        "state": state,
    }


def skill_map(
    mastery: dict,
    prereq_map: dict,
    now_days: dict | None = None,
    threshold: float = MASTERY_THRESHOLD,
) -> list[dict]:
    """Return the full learner map, including unknown and locked skills."""
    now_days = now_days or {}
    decayed = {
        skill: {**row, "estimate": decay(row["estimate"], now_days.get(skill, 0.0))}
        for skill, row in mastery.items()
        if row.get("estimate") is not None
    }
    all_skills = set(decayed) | set(prereq_map)
    for prereqs in prereq_map.values():
        all_skills.update(str(value) for value in prereqs)
    return [readiness(skill, prereq_map, decayed, threshold) for skill in sorted(all_skills)]


def weakest_skills(skill_rows: Iterable[dict], n: int = 3) -> list[dict]:
    """Return actionable weak skills; locked skills are never recommended."""
    reachable = [
        row
        for row in skill_rows
        if row.get("state") != "locked" and row.get("estimate") is not None
    ]
    return sorted(reachable, key=lambda row: row["estimate"])[:n]
