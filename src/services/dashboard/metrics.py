"""Pure dashboard aggregations; no database or rendering dependency."""

from __future__ import annotations

from collections.abc import Iterable
from statistics import mean


def _row(value) -> dict:
    return value.to_dict() if hasattr(value, "to_dict") else dict(value)


def learner_summary(mastery_rows: Iterable) -> dict:
    rows = [_row(row) for row in mastery_rows]
    estimates = [float(row["estimate"]) for row in rows if row.get("estimate") is not None]
    mastered = [
        row for row in rows if row.get("estimate", 0) >= 0.8 and row.get("confidence", 0) >= 0.5
    ]
    weakest = sorted(rows, key=lambda row: row.get("estimate", 1.0))[:3]
    return {
        "skills_measured": len(rows),
        "average_mastery": float(mean(estimates)) if estimates else None,
        "mastered_skills": len(mastered),
        "mean_confidence": (
            float(mean([row.get("confidence", 0) for row in rows])) if rows else None
        ),
        "weakest_skills": [
            {
                "skill_id": row.get("skill_id"),
                "estimate": row.get("estimate"),
                "confidence": row.get("confidence"),
            }
            for row in weakest
        ],
    }


def class_summary(learners: dict[str, Iterable]) -> dict:
    summaries = {learner_id: learner_summary(rows) for learner_id, rows in learners.items()}
    averages = [
        row["average_mastery"] for row in summaries.values() if row["average_mastery"] is not None
    ]
    return {
        "learners": len(summaries),
        "average_mastery": float(mean(averages)) if averages else None,
        "learner_summaries": summaries,
    }


def skill_heatmap(rows: Iterable[dict]) -> list[dict]:
    """Compact rows suitable for a frontend heatmap/grid."""
    return [
        {
            "skill_id": row.get("skill_id"),
            "estimate": row.get("estimate"),
            "confidence": row.get("confidence"),
            "state": row.get("state", "in_progress"),
        }
        for row in rows
    ]
