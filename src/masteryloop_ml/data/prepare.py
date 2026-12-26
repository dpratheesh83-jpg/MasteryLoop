"""Prepare a KT interaction dataset from CSV/parquet or an in-memory frame."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .sequences import build_sequences


def prepare_dataset(
    source: str | Path | pd.DataFrame,
    output_dir: str | Path = "data/processed",
) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        frame = source.copy()
    else:
        path = Path(source)
        frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    # Canonical names are learner_id/item_id; accept the M2 names too.
    frame = frame.rename(columns={"user_id": "learner_id", "problem_id": "item_id"})
    required = {"learner_id", "item_id", "correct"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing KT columns: {sorted(missing)}")
    if "skill_id" not in frame:
        frame["skill_id"] = frame["item_id"].astype(str)
    frame["correct"] = frame["correct"].astype(int).clip(0, 1)
    if "order_id" not in frame:
        frame["order_id"] = range(len(frame))
    frame = frame.sort_values(["learner_id", "order_id"], kind="stable").reset_index(drop=True)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output / "kt_interactions.parquet", index=False)
    # Sequences are deliberately rebuilt from the canonical interaction table,
    # so no stale encoded dataset can silently leak answers.
    sequences = build_sequences(frame)
    import joblib

    joblib.dump(sequences, output / "kt_sequences.joblib")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="CSV or parquet interaction log")
    parser.add_argument("--output-dir", default="data/processed")
    args = parser.parse_args()
    frame = prepare_dataset(args.source, args.output_dir)
    print(f"prepared {len(frame)} interactions for {frame.learner_id.nunique()} learners")


if __name__ == "__main__":
    main()
