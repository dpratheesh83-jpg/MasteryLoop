"""Compatibility event parser for the original Redis consumer tests."""

from __future__ import annotations

import json


def parse(entry: dict) -> dict:
    payload = entry.get("payload", entry)
    data = json.loads(payload) if isinstance(payload, str) else dict(payload)
    required = {"interaction_id", "learner_id", "item_id"}
    missing = required - set(data)
    if missing:
        raise ValueError(f"missing event fields: {sorted(missing)}")
    return data
