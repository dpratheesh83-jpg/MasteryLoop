"""Evaluate BKT/SAKT predictions and write the M3 gate report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..data.sequences import build_sequences
from .bkt_baseline import BktParams, sequence_predictions
from .evaluate import compare


def evaluate_predictions(labels, bkt_predictions, sakt_predictions=None, skills=None) -> dict:
    challenger_available = sakt_predictions is not None
    if not challenger_available:
        # Keep the report schema stable for CI, but explicitly mark that no
        # challenger was evaluated. The dual gates therefore cannot pass.
        sakt_predictions = np.asarray(bkt_predictions, dtype=float)
    report = compare(labels, bkt_predictions, sakt_predictions, skills=skills)
    report["challenger_available"] = challenger_available
    if not challenger_available:
        report["recommendation"] = "ship BKT: no SAKT challenger was evaluated"
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/processed/kt_interactions.parquet")
    parser.add_argument("--bkt", default="artifacts/bkt_params.joblib")
    parser.add_argument("--sakt-predictions", help="optional parquet with label/prediction columns")
    parser.add_argument("--output", default="reports/m3_kt.json")
    args = parser.parse_args(argv)
    frame = pd.read_parquet(args.input)
    params = joblib.load(args.bkt)
    labels, baseline = [], []
    for sequence in build_sequences(frame):
        skill_params = params.get(str(sequence["skill_id"]), BktParams())
        predictions, _ = sequence_predictions(sequence["corrects"], skill_params)
        labels.extend(sequence["corrects"])
        baseline.extend(predictions.tolist())
    challenger = None
    if args.sakt_predictions:
        challenger_frame = pd.read_parquet(args.sakt_predictions)
        challenger = challenger_frame["prediction"].to_numpy()
        labels = challenger_frame["label"].to_numpy() if "label" in challenger_frame else labels
    report = evaluate_predictions(labels, baseline, challenger, frame.get("skill_id"))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=True), encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
