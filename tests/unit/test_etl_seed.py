import pandas as pd

from masteryloop.etl import normalise_interactions
from masteryloop_common.db.dag import assert_graph_is_acyclic
from scripts.seed import demo_seed


def test_etl_reads_directory_and_deduplicates_first_attempt(tmp_path):
    pd.DataFrame(
        {
            "learner_id": ["u1", "u1"],
            "item_id": ["i1", "i1"],
            "is_correct": [1, 0],
            "timestamp": [1, 2],
        }
    ).to_csv(tmp_path / "a.csv", index=False)
    pd.DataFrame({"user_id": ["u2"], "problem_id": ["i2"], "correct": [1], "order_id": [3]}).to_csv(
        tmp_path / "b.csv", index=False
    )
    frame = normalise_interactions(tmp_path)
    assert len(frame) == 2
    assert frame.iloc[0]["correct"] == 1
    assert set(frame.columns) == {"user_id", "problem_id", "correct", "order_id"}


def test_seed_is_deterministic_and_covers_identity_lifecycle():
    first = demo_seed()
    second = demo_seed()
    assert first == second
    assert {"users", "classes", "enrollments", "skill_edges", "item_param_history"} <= set(first)
    edges = [(row["prereq_id"], row["skill_id"]) for row in first["skill_edges"]]
    assert_graph_is_acyclic(edges)
    assert len(first["item_param_history"]) == len(first["items"])
