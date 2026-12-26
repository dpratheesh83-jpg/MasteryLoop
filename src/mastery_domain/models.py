"""High-level domain dataclasses shared across services and the domain library."""

from __future__ import annotations

from dataclasses import dataclass, field

from .irt import AbilityEstimate, IRTError, ItemParameters, Response

__all__ = [
    "Item",
    "MasteryState",
    "SessionState",
    "ItemParameters",
    "Response",
    "IRTError",
    "AbilityEstimate",
]


@dataclass
class Item:
    """An assessment item with its calibrated parameters and skill mapping."""

    item_id: str
    item_code: str
    stem: str
    content_area: str  # fundamentals | application | analysis | synthesis
    parameters: ItemParameters | None = None
    skill_ids: list[str] = field(default_factory=list)
    options: dict[str, dict] = field(default_factory=dict)
    item_type: str = "mcq"

    def option_text(self, label: str) -> str | None:
        opt = self.options.get(label)
        return opt.get("text") if opt else None

    def misconception(self, label: str) -> str | None:
        opt = self.options.get(label)
        return opt.get("misconception") if opt else None


@dataclass
class MasteryState:
    """Per-learner, per-skill competency estimate."""

    learner_id: str
    skill_id: str
    skill_theta: float
    standard_error: float
    evidence_items: int = 0
    status: str = "unknown"  # unknown | developing | proficient | mastered | at_risk


@dataclass
class SessionState:
    """In-memory adaptive session state (persisted to Redis and Postgres)."""

    session_id: str
    learner_id: str
    assessment_id: str | None = None
    theta: float = 0.0
    standard_error: float = float("inf")
    administered_ids: list[str] = field(default_factory=list)
    responses: list = field(default_factory=list)
    stop_reason: str | None = None
    engine_version: str = "masteryloop-0.6"

    @property
    def items_administered(self) -> int:
        return len(self.administered_ids)

    def last_estimate(self) -> AbilityEstimate | None:
        return None
