"""M6 drift and item-bank health monitoring.

The functions accept dictionaries or SQLAlchemy-like rows and return JSON-safe
reports. They are intentionally usable in batch jobs and HTTP dashboards.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

import numpy as np


def _get(row, key: str, default=None):
    return row.get(key, default) if isinstance(row, dict) else getattr(row, key, default)


def population_stability_index(reference, current, bins: int = 10) -> float:
    """PSI for two numeric samples; 0 means identical distributions."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if not len(reference) or not len(current):
        return float("nan")
    low = min(float(reference.min()), float(current.min()))
    high = max(float(reference.max()), float(current.max()))
    if low == high:
        return 0.0
    edges = np.linspace(low, high, bins + 1)
    ref_counts = np.histogram(reference, bins=edges)[0] / len(reference)
    cur_counts = np.histogram(current, bins=edges)[0] / len(current)
    ref_counts = np.clip(ref_counts, 1e-6, 1)
    cur_counts = np.clip(cur_counts, 1e-6, 1)
    return float(np.sum((cur_counts - ref_counts) * np.log(cur_counts / ref_counts)))


def drift_report(
    reference: dict[str, list[float]], current: dict[str, list[float]], threshold: float = 0.25
) -> dict:
    metrics = {}
    for name in sorted(set(reference) | set(current)):
        value = population_stability_index(reference.get(name, []), current.get(name, []))
        metrics[name] = {
            "psi": value,
            "status": "drift" if not np.isfinite(value) or value >= threshold else "stable",
            "threshold": threshold,
        }
    drifted = [name for name, row in metrics.items() if row["status"] == "drift"]
    return {
        "metrics": metrics,
        "drifted_metrics": drifted,
        "status": "drift" if drifted else "stable",
    }


def bank_health_report(items: Iterable, max_exposure: int = 100, min_exposure: int = 2) -> dict:
    rows = []
    content_areas = Counter()
    for item in items:
        item_id = str(_get(item, "item_code", _get(item, "item_id", _get(item, "id", "unknown"))))
        raw_state = _get(item, "state", "unknown")
        state = raw_state.value if hasattr(raw_state, "value") else str(raw_state)
        a = _get(item, "a")
        b = _get(item, "b")
        c = _get(item, "c", 0.0)
        exposure = int(_get(item, "exposure_count", 0) or 0)
        content_area = str(_get(item, "content_area", "unknown"))
        content_areas[content_area] += 1
        flags = []
        if a is None or b is None:
            flags.append("uncalibrated")
        else:
            if float(a) < 0.5:
                flags.append("low_discrimination")
            if float(b) < -2.0:
                flags.append("too_easy")
            if float(b) > 2.0:
                flags.append("too_hard")
        if exposure == 0 and state == "active":
            flags.append("never_administered")
        elif exposure < min_exposure and state == "active":
            flags.append("under_exposed")
        if exposure > max_exposure:
            flags.append("over_exposed")
        rows.append(
            {
                "item_id": item_id,
                "state": state,
                "content_area": content_area,
                "a": a,
                "b": b,
                "c": c,
                "exposure_count": exposure,
                "flags": flags,
            }
        )
    flag_counts = Counter(flag for row in rows for flag in row["flags"])
    return {
        "summary": {
            "items": len(rows),
            "active_items": sum(row["state"] == "active" for row in rows),
            "uncalibrated": flag_counts["uncalibrated"],
            "content_areas": dict(content_areas),
            "flags": dict(flag_counts),
        },
        "items": rows,
    }
