"""First-attempt extraction, quality filtering and learner-wise splitting."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PROCESSED, RAW, SEED, load_cfg

NEEDED = ["user_id", "problem_id", "correct"]


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    aliases = {"learner_id": "user_id", "item_id": "problem_id", "response_correct": "correct"}
    return df.rename(columns={key: value for key, value in aliases.items() if key in df})


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Load CSV/parquet and retain only the first attempt per learner and item."""
    if path is None:
        candidates = sorted((RAW / "assistments").glob("*.csv")) + sorted(
            (RAW / "assistments").glob("*.parquet")
        )
        if not candidates:
            candidates = sorted(RAW.glob("*.csv")) + sorted(RAW.glob("*.parquet"))
        if not candidates:
            raise FileNotFoundError("Place an ASSISTments CSV/parquet under data/raw")
        path = candidates[0]
    path = Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, encoding="latin-1", low_memory=False)
    df = _normalise_columns(df)
    missing = set(NEEDED) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns {sorted(missing)} in {path.name}")
    if "order_id" not in df:
        df["order_id"] = np.arange(len(df))
    df = df[NEEDED + ["order_id"]].dropna().copy()
    df["correct"] = (df["correct"].astype(float) > 0).astype(int)
    df = df.sort_values("order_id", kind="stable").drop_duplicates(
        ["user_id", "problem_id"], keep="first"
    )
    return df.reset_index(drop=True)


def filter_thin(df: pd.DataFrame, min_item: int, min_user: int) -> pd.DataFrame:
    """Iteratively remove items/learners with too few observations."""
    result = df.copy()
    for _ in range(3):
        before = len(result)
        result = result[result.groupby("problem_id")["correct"].transform("size") >= min_item]
        result = result[result.groupby("user_id")["correct"].transform("size") >= min_user]
        if len(result) == before:
            break
    return result.reset_index(drop=True)


def learner_split(
    df: pd.DataFrame, test_frac: float = 0.15, val_frac: float = 0.15, seed: int = SEED
) -> pd.DataFrame:
    """Assign whole learners, never individual responses, to train/val/test."""
    users = np.array(sorted(df["user_id"].unique()))
    np.random.default_rng(seed).shuffle(users)
    n_test = int(round(len(users) * test_frac))
    n_val = int(round(len(users) * val_frac))
    test_users = set(users[:n_test])
    val_users = set(users[n_test : n_test + n_val])
    split = np.where(
        df["user_id"].isin(test_users),
        "test",
        np.where(df["user_id"].isin(val_users), "val", "train"),
    )
    return df.assign(split=split)


def prepare(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_cfg()["split"]
    filtered = filter_thin(df, cfg["min_item_responses"], cfg["min_user_responses"])
    return learner_split(filtered, cfg["test_frac"], cfg["val_frac"], int(cfg.get("seed", SEED)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="CSV or parquet input; defaults to data/raw discovery")
    parser.add_argument("--output", default=str(PROCESSED / "dataset.parquet"))
    args = parser.parse_args()
    cfg = load_cfg()
    cfg["split"]["seed"] = cfg.get("seed", SEED)
    dataset = prepare(load_raw(args.input), cfg["split"])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(output, index=False)
    print(
        f"{dataset.user_id.nunique()} learners, {dataset.problem_id.nunique()} items, {len(dataset)} responses"
    )
    print("learners per split:", dataset.groupby("split")["user_id"].nunique().to_dict())


if __name__ == "__main__":
    main()
