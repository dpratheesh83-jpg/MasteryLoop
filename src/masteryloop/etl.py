"""Editable ETL normalization for EdNet/ASSISTments-like interaction logs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

COLUMN_ALIASES = {
    "user_id": ["user_id", "learner_id", "student_id", "UserId"],
    "problem_id": ["problem_id", "item_id", "question_id", "ProblemId"],
    "correct": ["correct", "is_correct", "response_correct", "Correct"],
    "order_id": ["order_id", "timestamp", "Timestamp", "sequence"],
}


def normalise_interactions(source: str | Path | pd.DataFrame) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        frame = source.copy()
    else:
        path = Path(source)
        if path.is_dir():
            files = sorted(path.glob("*.csv")) + sorted(path.glob("*.parquet"))
            if not files:
                raise FileNotFoundError(f"no CSV or parquet files under {path}")
            frame = pd.concat([normalise_interactions(file) for file in files], ignore_index=True)
        else:
            frame = (
                pd.read_parquet(path)
                if path.suffix == ".parquet"
                else pd.read_csv(path, low_memory=False)
            )
    rename = {}
    for canonical, candidates in COLUMN_ALIASES.items():
        for candidate in candidates:
            if candidate in frame.columns:
                rename[candidate] = canonical
                break
    frame = frame.rename(columns=rename)
    required = {"user_id", "problem_id", "correct"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing interaction columns: {sorted(missing)}")
    if "order_id" not in frame:
        frame["order_id"] = range(len(frame))
    frame = frame[["user_id", "problem_id", "correct", "order_id"]].dropna().copy()
    frame["correct"] = (frame["correct"].astype(float) > 0).astype(int)
    frame = frame.sort_values("order_id", kind="stable").drop_duplicates(
        ["user_id", "problem_id"], keep="first"
    )
    return frame.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("--output", default="data/processed/ednet_normalised.parquet")
    args = parser.parse_args()
    frame = normalise_interactions(args.input)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    print(f"wrote {len(frame)} first-attempt interactions to {output}")


if __name__ == "__main__":
    main()
