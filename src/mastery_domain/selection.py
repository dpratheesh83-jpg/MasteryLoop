"""Item selection with exposure control and content balancing.

Pure maximum-information selection repeatedly picks the few best items, causing
question leaks and bank exhaustion. This module balances:

1. Maximum Fisher information at the current theta.
2. A hard exposure cap: items administered too often are disqualified entirely.
3. Top-K randomisation among the most informative items.
4. Content balancing: an underrepresented content area is prioritised.

The psychometric core lives in :mod:`mastery_domain.irt`; this module only
applies the operational constraints on top of it.
"""

from __future__ import annotations

import random

from .irt import information
from .models import Item


def select_next_item(
    candidates: list[Item],
    current_theta: float,
    already_administered_ids: set[str],
    exposure_counts: dict[str, int],
    max_exposure_per_item: int = 100,
    top_k: int = 5,
    needed_content_area: str | None = None,
    rng: random.Random | None = None,
) -> Item | None:
    """Choose the next item for a learner.

    Returns ``None`` when no eligible item remains (bank exhausted for this
    learner), which the session service turns into a ``bank_exhausted`` stop.
    """
    rng = rng or random.Random()

    eligible: list[Item] = []
    for item in candidates:
        if item.item_id in already_administered_ids:
            continue
        if exposure_counts.get(item.item_id, 0) >= max_exposure_per_item:
            continue
        eligible.append(item)

    if not eligible:
        return None

    if needed_content_area:
        matches = [i for i in eligible if i.content_area == needed_content_area]
        if matches:
            eligible = matches

    def item_info(item: Item) -> float:
        if item.parameters is None:
            return 0.0
        return information(current_theta, item.parameters)

    eligible.sort(key=item_info, reverse=True)
    k = min(top_k, len(eligible))
    return rng.choice(eligible[:k])


def content_quota_status(
    administered: list[Item], content_mix: dict[str, float]
) -> dict[str, dict]:
    """How far each content area is from its target share of the session.

    ``content_mix`` maps area -> target fraction. Areas with no target are
    ignored. Used by the session service to decide which area to request next.
    """
    total = len(administered)
    counts: dict[str, int] = {}
    for item in administered:
        counts[item.content_area] = counts.get(item.content_area, 0) + 1
    out: dict[str, dict] = {}
    for area, target in content_mix.items():
        actual = counts.get(area, 0) / total if total else 0.0
        out[area] = {
            "target": float(target),
            "actual": float(actual),
            "deficit": float(target) - float(actual),
            "count": counts.get(area, 0),
        }
    return out


def most_deficient_area(administered: list[Item], content_mix: dict[str, float]) -> str | None:
    """The content area furthest below its target share, if any is deficient."""
    status = content_quota_status(administered, content_mix)
    if not status:
        return None
    worst = max(status.items(), key=lambda kv: kv[1]["deficit"])
    return worst[0] if worst[1]["deficit"] > 0 else None
