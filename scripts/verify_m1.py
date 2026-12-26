"""M1 acceptance checks: schema, DAG, IRT and event contracts."""

from __future__ import annotations

import math

from mastery_domain import ItemParameters, Response, estimate_ability, probability
from masteryloop_common.db import models  # noqa: F401
from masteryloop_common.db.base import Base
from masteryloop_common.db.dag import DAGCycleError, assert_graph_is_acyclic, topological_order
from masteryloop_common.events import InteractionEvent
from scripts.seed import demo_seed


def main() -> None:
    expected = {
        "users",
        "learners",
        "skills",
        "skill_edges",
        "items",
        "assessments",
        "sessions",
        "interactions",
        "mastery",
    }
    missing = expected - set(Base.metadata.tables)
    assert not missing, f"missing canonical tables: {missing}"
    edges = [("a", "b"), ("b", "c")]
    assert_graph_is_acyclic(edges)
    assert topological_order(["a", "b", "c"], edges) == ["a", "b", "c"]
    try:
        assert_graph_is_acyclic([("a", "b"), ("b", "a")])
    except DAGCycleError:
        pass
    else:
        raise AssertionError("cycle was not rejected")
    item = ItemParameters("verify", a=1.2, b=0.5, c=0.2)
    assert math.isclose(probability(0.5, item), 0.6, rel_tol=1e-9)
    result = estimate_ability([Response(item, True), Response(item, False), Response(item, True)])
    assert result.converged and -4 <= result.theta <= 4
    event = InteractionEvent(
        learner_id="12345678-1234-5678-1234-567812345678",
        item_id="12345678-1234-5678-1234-567812345679",
        shown_at="2026-01-01T00:00:00+00:00",
    )
    assert InteractionEvent.from_redis_dict(event.to_redis_dict()).learner_id == event.learner_id
    seed = demo_seed()
    expected_seed = {
        "users",
        "classes",
        "enrollments",
        "skill_edges",
        "assessments",
        "item_param_history",
    }
    assert expected_seed <= set(seed)
    assert len(seed["users"]) == 5 and len(seed["enrollments"]) == 3
    print(
        f"M1 OK: {len(Base.metadata.tables)} canonical tables; DAG, IRT, events and seed verified"
    )


if __name__ == "__main__":
    main()
