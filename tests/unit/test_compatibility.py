import random

import pytest

from libs.mastery_domain.models import Item as LegacyItem
from libs.mastery_domain.selection import select_next_item as legacy_select
from mastery_domain import ItemParameters
from masteryloop_common.db.dag import get_topological_skill_order
from masteryloop_ml.data.splits import assign, check_no_learner_leak, truncate_at_origin
from masteryloop_ml.kt.encoding import encode_interaction, encode_sequence


def test_legacy_item_and_selection_signatures():
    bank = [
        LegacyItem("1", "fundamentals", [], ItemParameters("1", 2.0, 0.0, 0.25)),
        LegacyItem("2", "fundamentals", [], ItemParameters("2", 1.0, 0.0, 0.25)),
    ]
    selected = legacy_select(
        theta=0.0,
        bank=bank,
        administered_ids={"1"},
        exposure_caps={},
        content_shares={},
        current_content_counts={"fundamentals": 0},
        target_shares={"fundamentals": 1.0},
        rng=random.Random(1),
    )
    assert selected.item_id == "2"


def test_zero_based_encoding_matches_original_contract():
    assert encode_interaction(0, False, 10) == 1
    assert encode_interaction(0, True, 10) == 11
    interactions, next_items, targets = encode_sequence([3, 7, 2], [True, False, True], 10, 5)
    first = int(next(i for i, value in enumerate(next_items) if value > 0))
    assert interactions[first] == 0
    assert next_items[first] == 4
    assert interactions[first + 1] == encode_interaction(3, True, 10)
    assert targets[first] == 1


def test_legacy_split_and_dag_helpers():
    assert assign(["a", "b"]) == assign(["a", "b"])
    assert check_no_learner_leak(["a"], ["b"]) == []
    assert check_no_learner_leak(["a"], ["a"])[0].startswith("1 learners")
    assert truncate_at_origin(list(range(5)), 2) == {"history": [0, 1], "target": 2}
    assert get_topological_skill_order(["a", "b"], [("a", "b")]) == ["a", "b"]
    with pytest.raises(ValueError):
        truncate_at_origin([1, 2], 0)
