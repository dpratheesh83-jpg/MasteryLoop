import uuid
from datetime import UTC, datetime

import pytest

from masteryloop_common.db import models  # noqa: F401
from masteryloop_common.db.base import Base
from masteryloop_common.db.dag import DAGCycleError, assert_graph_is_acyclic, topological_order
from masteryloop_common.events import InteractionEvent


def test_schema_contains_merged_milestone_tables():
    expected = {
        "users",
        "items",
        "item_param_history",
        "assessments",
        "sessions",
        "interactions",
        "mastery",
        "integrity_cases",
        "audit_log",
    }
    assert expected <= set(Base.metadata.tables)
    assert (
        Base.metadata.tables["interactions"].kwargs["postgresql_partition_by"] == "RANGE (shown_at)"
    )


def test_dag_rejects_cycles_and_sorts_prerequisites():
    edges = [("a", "b"), ("b", "c")]
    assert topological_order(["a", "b", "c"], edges) == ["a", "b", "c"]
    with pytest.raises(DAGCycleError):
        assert_graph_is_acyclic([("a", "b"), ("b", "a")])
    with pytest.raises(DAGCycleError):
        assert_graph_is_acyclic([("a", "a")])


def test_event_round_trip_preserves_contract():
    event = InteractionEvent(
        learner_id=uuid.uuid4(),
        item_id=uuid.uuid4(),
        skill_ids=[uuid.uuid4()],
        response="A",
        correct=True,
        shown_at=datetime.now(UTC),
    )
    restored = InteractionEvent.from_redis_dict(event.to_redis_dict())
    assert restored.learner_id == event.learner_id
    assert restored.skill_ids == event.skill_ids
    assert restored.correct is True
