"""Compatibility selector supporting both team selection signatures."""

from __future__ import annotations

import random

from mastery_domain.irt import IRTError, information
from mastery_domain.selection import select_next_item as _canonical_select


class SelectionError(IRTError):
    pass


def _legacy_select(
    theta: float,
    bank: list,
    administered_ids: set[str],
    exposure_caps: dict[str, float],
    content_shares: dict[str, float],
    current_content_counts: dict[str, int],
    target_shares: dict[str, float] | None = None,
    top_k: int = 5,
    rng: random.Random | None = None,
):
    target_shares = target_shares or {
        "fundamentals": 0.25,
        "application": 0.35,
        "analysis": 0.20,
        "synthesis": 0.20,
    }
    rng = rng or random.Random()
    candidates = [
        item
        for item in bank
        if item.item_id not in administered_ids
        and exposure_caps.get(item.item_id, 0.0) < 1.0
        and item.parameters is not None
    ]
    if not candidates:
        raise SelectionError("No eligible items remaining in the bank")
    total = sum(current_content_counts.values())

    def deficit(area: str) -> float:
        current = current_content_counts.get(area, 0) / (total + 1) if total else 0.0
        return target_shares.get(area, 0.0) - current

    for area in sorted(target_shares, key=deficit, reverse=True):
        area_candidates = [item for item in candidates if item.content_area == area]
        if area_candidates:
            break
    else:
        raise SelectionError("Cannot meet content constraints with remaining items")
    ranked = sorted(
        area_candidates, key=lambda item: information(theta, item.parameters), reverse=True
    )
    return rng.choice(ranked[:top_k])


def select_next_item(*args, **kwargs):
    if "bank" in kwargs or "theta" in kwargs:
        return _legacy_select(**kwargs)
    return _canonical_select(*args, **kwargs)


__all__ = ["SelectionError", "select_next_item"]
