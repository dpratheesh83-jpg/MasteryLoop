"""Fit and persist per-skill BKT parameters."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import joblib
import pandas as pd

from .bkt_baseline import fit_per_skill


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/processed/kt_interactions.parquet")
    parser.add_argument("--output", default="artifacts/bkt_params.joblib")
    args = parser.parse_args(argv)
    frame = pd.read_parquet(args.input)
    params = fit_per_skill(frame.to_dict("records"))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(params, output)
    print(json.dumps({skill: asdict(value) for skill, value in params.items()}, indent=2))


if __name__ == "__main__":
    main()
