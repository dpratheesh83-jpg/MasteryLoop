"""Generate a deterministic synthetic data set and run the complete M2 flow.

This makes the project testable on a laptop without downloading private or large
public data. Replace ``data/processed/dataset.parquet`` with real data for an
experiment; the model code and gates are identical.
"""

from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd

from . import tracking
from .config import ARTIFACTS, PROCESSED, REPORTS, load_cfg
from .evaluate import evaluate_frame
from .features import simulate
from .promote import check_gates
from .split import learner_split
from .train import fit_2pl


def make_demo_dataset(
    n_learners: int = 1000, n_items: int = 40, seed: int = 20260911
) -> pd.DataFrame:
    # Independent responses across a longer ordered sequence make the
    # first/second-half protocol honest; no answer is copied between halves.
    dataset, _, _ = simulate(n_learners, n_items, k_per_learner=min(36, n_items), seed=seed)
    return learner_split(dataset, test_frac=0.2, val_frac=0.2, seed=seed)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    cfg = load_cfg()
    dataset = make_demo_dataset()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(PROCESSED / "dataset.parquet", index=False)
    train = dataset[dataset.split == "train"]
    items, _ = fit_2pl(train, cfg["model"]["l2"], cfg["model"]["outer_iters"])
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"items": items, "param_version": 1}, ARTIFACTS / "model.joblib")
    report = evaluate_frame(dataset, items, cfg)
    tracking.write_report(report)
    verdict = check_gates(report)
    tracking.write_report(verdict, "m2_promotion.json")
    print(
        json.dumps(
            {"rows": len(dataset), "report": str(REPORTS / "m2_report.json"), "gates": verdict},
            indent=2,
            allow_nan=True,
        )
    )


if __name__ == "__main__":
    main()
