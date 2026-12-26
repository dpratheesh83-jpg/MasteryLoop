"""Transparent 2PL calibration by alternating Newton updates.

The model is intentionally small and inspectable: item parameters are fitted by
regularised logistic Newton steps, abilities by vectorised Newton steps with a
normal prior, and abilities are standardised for identifiability.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import tracking
from .config import PROCESSED, load_cfg
from .features import eap_theta, halves, p_correct


def _safe_auc(y, p) -> float:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def fit_item(theta, y, l2: float = 0.1, steps: int = 10) -> tuple[float, float]:
    """Fit one item's logistic curve; return ``(discrimination, difficulty)``."""
    theta = np.asarray(theta, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(theta) < 2 or len(np.unique(y)) < 2:
        return 1.0, 0.0
    weights = np.array([1.0, 0.0])
    design = np.c_[theta, np.ones_like(theta)]
    for _ in range(steps):
        p = np.clip(1.0 / (1.0 + np.exp(-np.clip(design @ weights, -50, 50))), 1e-6, 1 - 1e-6)
        gradient = design.T @ (y - p) - l2 * weights
        variance = np.maximum(p * (1 - p), 1e-4)
        hessian = (design * variance[:, None]).T @ design + l2 * np.eye(2)
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
        step = np.clip(step, -2.0, 2.0)
        weights = weights + step
        weights[0] = np.clip(weights[0], 0.05, 5.0)
        if np.max(np.abs(step)) < 1e-5:
            break
    discrimination = float(np.clip(weights[0], 0.2, 3.5))
    difficulty = float(np.clip(-weights[1] / discrimination, -4.0, 4.0))
    return discrimination, difficulty


def fit_2pl(train: pd.DataFrame, l2: float = 0.1, outer_iters: int = 8):
    """Return calibrated item parameters and standardised learner abilities."""
    required = {"user_id", "problem_id", "correct"}
    if not required <= set(train.columns):
        raise ValueError(f"training data needs {sorted(required)}")
    if train.empty:
        raise ValueError("cannot fit an empty training set")
    users = {value: index for index, value in enumerate(sorted(train["user_id"].unique()))}
    items = {value: index for index, value in enumerate(sorted(train["problem_id"].unique()))}
    u = train["user_id"].map(users).to_numpy(dtype=int)
    j = train["problem_id"].map(items).to_numpy(dtype=int)
    y = train["correct"].to_numpy(dtype=float)
    percentages = train.groupby("user_id")["correct"].mean().reindex(list(users)).to_numpy()
    percentages = np.clip(percentages, 0.02, 0.98)
    theta = np.log(percentages / (1 - percentages))
    theta = np.clip(theta, -3, 3)
    theta = (theta - theta.mean()) / max(float(theta.std()), 1e-6)
    a = np.ones(len(items))
    b = np.zeros(len(items))
    item_rows = [np.flatnonzero(j == index) for index in range(len(items))]
    for _ in range(max(1, outer_iters)):
        for index, rows in enumerate(item_rows):
            if len(rows):
                a[index], b[index] = fit_item(theta[u[rows]], y[rows], l2)
        for _ in range(3):
            p = np.clip(p_correct(theta[u], a[j], b[j]), 1e-6, 1 - 1e-6)
            gradient = -theta.copy()
            information = np.ones(len(users))
            np.add.at(gradient, u, a[j] * (y - p))
            np.add.at(information, u, a[j] ** 2 * p * (1 - p))
            theta = np.clip(theta + np.clip(gradient / np.maximum(information, 1e-6), -1, 1), -5, 5)
        theta = (theta - theta.mean()) / max(float(theta.std()), 1e-6)
    counts = train.groupby("problem_id")["correct"].size()
    result = pd.DataFrame(
        {
            "problem_id": list(items),
            "a": a,
            "b": b,
            "c": np.zeros(len(items)),
            "n_responses": counts.reindex(list(items)).fillna(0).to_numpy(dtype=int),
        }
    )
    return result, theta


def protocol_auc(items: pd.DataFrame, holdout: pd.DataFrame) -> float:
    """Estimate ability from each held-out learner's first half, predict second half."""
    y, p, _, _ = model_predictions(items, holdout)
    return _safe_auc(y, p)


def model_predictions(items: pd.DataFrame, holdout: pd.DataFrame):
    parameters = items.set_index("problem_id")
    known = holdout[holdout["problem_id"].isin(parameters.index)].copy()
    first, second = halves(known)
    predictions, labels = [], []
    for user_id, second_rows in second.groupby("user_id", sort=False):
        first_rows = first[first["user_id"] == user_id]
        if first_rows.empty or second_rows.empty:
            continue
        first_params = parameters.loc[first_rows["problem_id"]]
        second_params = parameters.loc[second_rows["problem_id"]]
        theta = eap_theta(
            first_params["a"].to_numpy(),
            first_params["b"].to_numpy(),
            first_rows["correct"].to_numpy(),
        )
        predictions.append(
            p_correct(theta, second_params["a"].to_numpy(), second_params["b"].to_numpy())
        )
        labels.append(second_rows["correct"].to_numpy())
    if not labels:
        return np.array([], dtype=int), np.array([], dtype=float), first, second
    return np.concatenate(labels), np.concatenate(predictions), first, second


def train_from_frame(train: pd.DataFrame, cfg: dict | None = None, log: bool = False) -> dict:
    cfg = cfg or load_cfg()
    items, _ = fit_2pl(train, cfg["model"]["l2"], cfg["model"]["outer_iters"])
    metrics = {"n_items": int(len(items)), "n_train_rows": int(len(train))}
    if log:
        tracking.save_model(items)
        tracking.log_to_mlflow(cfg, items, metrics)
    return {"items": items, "metrics": metrics}


def run(cfg: dict | None = None, log: bool = True) -> dict:
    cfg = cfg or load_cfg()
    dataset = pd.read_parquet(PROCESSED / "dataset.parquet")
    trained = train_from_frame(dataset[dataset.split == "train"], cfg, log=log)
    if log:
        tracking.save_model(trained["items"])
    return trained["metrics"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(log=not args.no_log), indent=2))


if __name__ == "__main__":
    main()
