"""Legacy item constructor with canonical domain parameter types.

The original Balakumar package used ``Item(item_id, content_area, skills,
parameters)`` while Aadhidharmar used the richer canonical keyword shape. This
adapter accepts both and exposes the same attributes to the shared selector.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mastery_domain.irt import AbilityEstimate, IRTError, ItemParameters, Response
from mastery_domain.models import MasteryState


@dataclass(frozen=True, init=False)
class Item:
    item_id: str
    item_code: str
    stem: str
    content_area: str
    parameters: ItemParameters | None
    skill_ids: list[str] = field(default_factory=list)
    options: dict = field(default_factory=dict)
    item_type: str = "mcq"

    def __init__(self, *args, **kwargs) -> None:
        legacy = "skills" in kwargs or (
            len(args) >= 3 and isinstance(args[2], list) and len(args) <= 4
        )
        if legacy:
            values = {
                "item_id": args[0] if len(args) > 0 else kwargs.get("item_id"),
                "content_area": (
                    args[1] if len(args) > 1 else kwargs.get("content_area", "fundamentals")
                ),
                "skill_ids": (
                    args[2] if len(args) > 2 else kwargs.get("skills", kwargs.get("skill_ids", []))
                ),
                "parameters": args[3] if len(args) > 3 else kwargs.get("parameters"),
            }
            values["item_code"] = kwargs.get("item_code", values["item_id"])
            values["stem"] = kwargs.get("stem", "")
        else:
            names = [
                "item_id",
                "item_code",
                "stem",
                "content_area",
                "parameters",
                "skill_ids",
                "options",
                "item_type",
            ]
            values = {name: args[index] for index, name in enumerate(names) if index < len(args)}
            values.update(kwargs)
            values.setdefault("item_code", values.get("item_id"))
            values.setdefault("stem", "")
            values.setdefault("content_area", "fundamentals")
            values.setdefault("parameters", None)
            values.setdefault("skill_ids", [])
            values.setdefault("options", {})
            values.setdefault("item_type", "mcq")
        for name in (
            "item_id",
            "item_code",
            "stem",
            "content_area",
            "parameters",
            "skill_ids",
            "options",
            "item_type",
        ):
            object.__setattr__(self, name, values.get(name))

    @property
    def skills(self) -> list[str]:
        return self.skill_ids


__all__ = [
    "Item",
    "ItemParameters",
    "Response",
    "AbilityEstimate",
    "IRTError",
    "MasteryState",
]
