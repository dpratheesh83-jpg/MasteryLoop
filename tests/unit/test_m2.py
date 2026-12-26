import numpy as np
import pandas as pd

from masteryloop.evaluate import evaluate_frame
from masteryloop.features import halves, simulate
from masteryloop.promote import check_gates
from masteryloop.split import learner_split
from masteryloop.train import fit_2pl


def test_learner_split_never_mixes_learners():
    frame = pd.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(20) for _ in range(3)],
            "problem_id": [1, 2, 3] * 20,
            "correct": [0, 1, 1] * 20,
        }
    )
    split = learner_split(frame, test_frac=0.2, val_frac=0.2, seed=4)
    membership = split.groupby("user_id")["split"].nunique()
    assert membership.max() == 1
    assert set(split.split) == {"train", "val", "test"}


def test_halves_are_chronological_and_nonempty():
    frame = pd.DataFrame(
        {
            "user_id": ["u"] * 4,
            "problem_id": [1, 2, 3, 4],
            "correct": [0, 1, 0, 1],
            "order_id": [3, 1, 4, 2],
        }
    )
    first, second = halves(frame)
    assert first.order_id.tolist() == [1, 2]
    assert second.order_id.tolist() == [3, 4]


def test_fit_and_evaluate_synthetic_data():
    frame, _, _ = simulate(100, 12, 15, seed=8)
    frame["order_id"] = frame.groupby("user_id").cumcount()
    frame = learner_split(frame, 0.2, 0.2, seed=8)
    items, _ = fit_2pl(frame[frame.split == "train"], outer_iters=2)
    assert len(items) == 12
    report = evaluate_frame(
        frame,
        items,
        {
            "model": {"l2": 0.1, "outer_iters": 2},
            "recovery": {"n_learners": 60, "n_items": 8, "k_per_learner": 10, "seed": 8},
        },
    )
    assert {"model", "baseline", "recovery", "derived"} <= set(report)
    assert np.isfinite(report["model"]["auc"])


def test_gate_verdict_is_explicit():
    report = {
        "model": {"auc": 0.8},
        "derived": {"auc_gain_vs_item_mean": 0.1, "auc_gain_vs_two_way": 0.02},
        "recovery": {"corr_a": 0.9, "rmse_b": 0.2},
    }
    verdict = check_gates(
        report,
        {
            "auc_min": 0.7,
            "gain_vs_item_mean_min": 0.03,
            "gain_vs_two_way_min": 0,
            "recovery_corr_a_min": 0.8,
            "recovery_rmse_b_max": 0.35,
        },
    )
    assert verdict["passes"]
    report["model"]["auc"] = 0.2
    assert not check_gates(report)["passes"]
