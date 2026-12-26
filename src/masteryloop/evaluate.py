"""Held-out prediction and parameter-recovery evaluation for M2."""

from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from . import tracking
from .baseline import ItemMean, TwoWay
from .config import ARTIFACTS, PROCESSED, load_cfg
from .train import fit_2pl, model_predictions


def safe_auc(labels, predictions) -> float:
    labels = np.asarray(labels, dtype=int)
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, np.asarray(predictions, dtype=float)))


def recovery(cfg: dict) -> dict:
    from .features import simulate

    settings = cfg["recovery"]
    frame, a_true, b_true = simulate(
        settings["n_learners"], settings["n_items"], settings["k_per_learner"], settings["seed"]
    )
    fitted, _ = fit_2pl(frame, cfg["model"]["l2"], cfg["model"]["outer_iters"])
    fitted = fitted.set_index("problem_id").loc[np.arange(settings["n_items"])]
    corr = np.corrcoef(fitted["a"].to_numpy(), a_true)[0, 1]
    return {
        "corr_a": float(corr) if np.isfinite(corr) else float("nan"),
        "rmse_b": float(np.sqrt(np.mean((fitted["b"].to_numpy() - b_true) ** 2))),
        "n_items": int(settings["n_items"]),
    }


def evaluate_frame(dataset: pd.DataFrame, items: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_cfg()
    train = dataset[dataset.split == "train"]
    test = dataset[dataset.split == "test"]
    if test.empty:
        test = dataset[dataset.split == "val"]
    labels, predictions, first, second = model_predictions(items, test)
    model_metrics = {
        "auc": safe_auc(labels, predictions),
        "brier": float(brier_score_loss(labels, predictions)) if len(labels) else float("nan"),
        "test_learners": int(second["user_id"].nunique()),
    }
    second_labels = second["correct"].to_numpy()
    item_mean = ItemMean().fit(train)
    two_way = TwoWay().fit(train)
    baseline_metrics = {
        "auc_item_mean": safe_auc(second_labels, item_mean.predict(second, first)),
        "auc_two_way": safe_auc(second_labels, two_way.predict(second, first)),
    }
    recovered = recovery(cfg)
    return {
        "model": model_metrics,
        "baseline": baseline_metrics,
        "recovery": recovered,
        "derived": {
            "auc_gain_vs_item_mean": model_metrics["auc"] - baseline_metrics["auc_item_mean"],
            "auc_gain_vs_two_way": model_metrics["auc"] - baseline_metrics["auc_two_way"],
        },
    }


def evaluate(dataset: pd.DataFrame | None = None, model_path=None, cfg: dict | None = None) -> dict:
    cfg = cfg or load_cfg()
    dataset = dataset if dataset is not None else pd.read_parquet(PROCESSED / "dataset.parquet")
    model_path = model_path or ARTIFACTS / "model.joblib"
    bundle = joblib.load(model_path)
    report = evaluate_frame(dataset, bundle["items"], cfg)
    report["param_version"] = bundle.get("param_version", 1)
    tracking.write_report(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="optional parquet dataset")
    parser.add_argument("--model", default=str(ARTIFACTS / "model.joblib"))
    args = parser.parse_args()
    dataset = pd.read_parquet(args.input) if args.input else None
    report = evaluate(dataset, args.model)
    print(json.dumps(report, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
