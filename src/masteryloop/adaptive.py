"""Adaptive session engine combining IRT estimation, selection and stopping."""

from __future__ import annotations

import random
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field

from mastery_domain import (
    Item,
    ItemParameters,
    Response,
    estimate_ability,
    select_next_item,
    should_stop,
)
from mastery_domain.selection import most_deficient_area


def _value(item, key: str, default=None):
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _item_from_row(item) -> Item:
    if isinstance(item, Item):
        return item
    item_id = str(_value(item, "item_id", _value(item, "id")))
    parameters = _value(item, "parameters")
    if parameters is None:
        a = _value(item, "a")
        if a is None:
            raise ValueError(f"item {item_id} has no calibrated parameters")
        parameters = ItemParameters(
            item_id=item_id,
            a=float(a),
            b=float(_value(item, "b", 0.0)),
            c=float(_value(item, "c", 0.0) or 0.0),
        )
    skill_ids = _value(item, "skill_ids", []) or []
    return Item(
        item_id=item_id,
        item_code=str(_value(item, "item_code", item_id)),
        stem=str(_value(item, "stem_md", _value(item, "stem", ""))),
        content_area=str(_value(item, "content_area", "fundamentals")),
        parameters=parameters,
        skill_ids=[str(value) for value in skill_ids],
    )


def adaptive_items(items: Iterable) -> list[Item]:
    """Normalise domain items and SQLAlchemy-like row/dict representations."""
    return [_item_from_row(item) for item in items]


@dataclass
class AdaptiveSession:
    """Stateful adaptive test; call ``next_item`` then ``submit_response``."""

    items: list[Item]
    learner_id: str
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    min_items: int = 8
    max_items: int = 30
    target_se: float = 0.30
    initial_theta: float = 0.0
    exposure_counts: dict[str, int] = field(default_factory=dict)
    content_mix: dict[str, float] | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        self.items = adaptive_items(self.items)
        self.rng = random.Random(self.seed)
        self.theta = self.initial_theta
        self.standard_error_value = float("inf")
        self.responses: list[Response] = []
        self.administered_ids: list[str] = []
        self.stop_reason: str | None = None
        self.current_item_id: str | None = None

    def next_item(self) -> Item | None:
        if self.stop_reason:
            return None
        stop, reason = should_stop(
            len(self.responses),
            self.standard_error_value,
            self.min_items,
            self.max_items,
            self.target_se,
        )
        if stop:
            self.stop_reason = reason
            return None
        item = select_next_item(
            self.items,
            self.theta,
            set(self.administered_ids),
            self.exposure_counts,
            max_exposure_per_item=100,
            top_k=5,
            needed_content_area=self._needed_content_area(),
            rng=self.rng,
        )
        if item is None:
            self.stop_reason = "bank_exhausted"
            return None
        self.administered_ids.append(item.item_id)
        self.current_item_id = item.item_id
        self.exposure_counts[item.item_id] = self.exposure_counts.get(item.item_id, 0) + 1
        return item

    def _needed_content_area(self) -> str | None:
        if not self.content_mix:
            return None
        administered = [item for item in self.items if item.item_id in self.administered_ids]
        return most_deficient_area(administered, self.content_mix)

    def submit_response(self, item_id: str, correct: bool, response: str | None = None) -> dict:
        if self.current_item_id is None:
            raise ValueError("request an item before submitting a response")
        if self.current_item_id != str(item_id):
            raise ValueError("response does not match the currently administered item")
        item = next(item for item in self.items if item.item_id == str(item_id))
        if item.parameters is None:
            raise ValueError("item has no calibrated parameters")
        self.responses.append(Response(item=item.parameters, correct=bool(correct)))
        estimate = estimate_ability(self.responses, initial_theta=self.theta)
        self.theta = estimate.theta
        self.standard_error_value = estimate.standard_error
        self.current_item_id = None
        stop, reason = should_stop(
            len(self.responses),
            self.standard_error_value,
            self.min_items,
            self.max_items,
            self.target_se,
        )
        if stop:
            self.stop_reason = reason
        return {
            "item_id": item.item_id,
            "correct": bool(correct),
            "response": response,
            "theta": self.theta,
            "standard_error": self.standard_error_value,
            "items_administered": len(self.responses),
            "stop": stop,
            "stop_reason": self.stop_reason,
        }

    def finish(self, reason: str | None = None) -> dict:
        if reason:
            self.stop_reason = reason
        if not self.stop_reason:
            self.stop_reason = "abandoned"
        return {
            "session_id": self.session_id,
            "learner_id": self.learner_id,
            "theta": self.theta,
            "standard_error": self.standard_error_value,
            "items_administered": len(self.responses),
            "stop_reason": self.stop_reason,
            "responses": [
                {"item_id": response.item.item_id, "correct": response.correct}
                for response in self.responses
            ],
        }
