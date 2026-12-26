"""Paths and defaults for the offline-capable M2 pipeline."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SPLITS = ROOT / "data" / "splits"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
SEED = 20260911

DEFAULT_CONFIG: dict[str, Any] = {
    "seed": SEED,
    "split": {
        "min_item_responses": 5,
        "min_user_responses": 4,
        "test_frac": 0.15,
        "val_frac": 0.15,
    },
    "model": {"l2": 0.10, "outer_iters": 8},
    "recovery": {"n_learners": 500, "n_items": 30, "k_per_learner": 20, "seed": SEED},
}


def load_cfg(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML over defaults; a missing config is a valid offline default."""
    cfg = deepcopy(DEFAULT_CONFIG)
    candidate = Path(path) if path else ROOT / "configs" / "train.yaml"
    if candidate.exists():
        with candidate.open(encoding="utf-8") as handle:
            supplied = yaml.safe_load(handle) or {}
        for section, values in supplied.items():
            if isinstance(values, dict) and isinstance(cfg.get(section), dict):
                cfg[section].update(values)
            else:
                cfg[section] = values
    return cfg
