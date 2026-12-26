"""Numerically stable psychometric feature helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sigmoid(x):
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out if out.ndim else float(out)


def p_correct(theta, a, b):
    """Two-parameter logistic probability, broadcasting all arguments."""
    return sigmoid(np.asarray(a) * (np.asarray(theta) - np.asarray(b)))


def eap_theta(a, b, correct, prior_mean: float = 0.0, prior_sd: float = 1.0) -> float:
    """Maximum-a-posteriori ability estimate with a normal prior.

    The prior matters for all-correct/all-incorrect response patterns, where an
    unregularised MLE would otherwise run to infinity.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    y = np.asarray(correct, dtype=float)
    if len(y) == 0:
        return float(prior_mean)
    theta = float(prior_mean)
    for _ in range(30):
        p = np.clip(p_correct(theta, a, b), 1e-6, 1 - 1e-6)
        score = float(np.sum(a * (y - p)) - (theta - prior_mean) / prior_sd**2)
        info = float(np.sum(a**2 * p * (1 - p)) + 1.0 / prior_sd**2)
        if info <= 1e-9:
            break
        step = float(np.clip(score / info, -1.0, 1.0))
        theta = float(np.clip(theta + step, -4.0, 4.0))
        if abs(step) < 1e-5:
            break
    return theta


def halves(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split each learner's time-ordered responses into first/second halves.

    No learner is allowed to contribute to both sides of the model-selection
    split; this function is only the within-learner prediction protocol.
    """
    ordered = df.sort_values(["user_id", "order_id"], kind="stable")
    first_parts, second_parts = [], []
    for _, group in ordered.groupby("user_id", sort=False):
        if len(group) < 2:
            continue
        midpoint = len(group) // 2
        first_parts.append(group.iloc[:midpoint])
        second_parts.append(group.iloc[midpoint:])
    if not first_parts:
        empty = ordered.iloc[0:0]
        return empty, empty.copy()
    return pd.concat(first_parts), pd.concat(second_parts)


def simulate(
    n_learners: int,
    n_items: int,
    k_per_learner: int,
    seed: int = 20260911,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Simulate a known-parameter data set for parameter-recovery tests."""
    rng = np.random.default_rng(seed)
    a_true = rng.uniform(0.65, 2.4, n_items)
    b_true = rng.uniform(-2.0, 2.0, n_items)
    abilities = rng.normal(0, 1, n_learners)
    rows: list[dict] = []
    for learner in range(n_learners):
        selected = rng.choice(n_items, size=min(k_per_learner, n_items), replace=False)
        probabilities = p_correct(abilities[learner], a_true[selected], b_true[selected])
        correct = rng.binomial(1, probabilities)
        for offset, (item, outcome) in enumerate(zip(selected, correct, strict=True)):
            rows.append(
                {
                    "user_id": f"sim-{learner:05d}",
                    "problem_id": int(item),
                    "correct": int(outcome),
                    "order_id": offset,
                }
            )
    return pd.DataFrame(rows), a_true, b_true
