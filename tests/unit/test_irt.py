import pytest

from mastery_domain import (
    IRTError,
    Item,
    ItemParameters,
    Response,
    estimate_ability,
    information,
    probability,
    should_stop,
    standard_error,
)
from mastery_domain.selection import select_next_item


def test_probability_matches_three_parameter_formula():
    item = ItemParameters("i", a=1.2, b=0.5, c=0.2)
    assert probability(0.5, item) == pytest.approx(0.6)
    assert probability(-4, item) > item.c
    assert probability(4, item) < 1


def test_information_and_standard_error_are_consistent():
    item = ItemParameters("i", a=1.0, b=0.0, c=0.0)
    assert information(0, item) == pytest.approx(0.25)
    assert standard_error(0, [item]) == pytest.approx(2.0)


def test_invalid_parameters_are_rejected():
    with pytest.raises(IRTError):
        ItemParameters("bad", a=0, b=0)
    with pytest.raises(IRTError):
        ItemParameters("bad", a=1, b=0, c=1)


def test_ability_estimation_and_degenerate_pattern():
    item = ItemParameters("i", a=1.2, b=0.0, c=0.1)
    result = estimate_ability([Response(item, True), Response(item, False), Response(item, True)])
    assert result.converged
    assert -4 <= result.theta <= 4
    boundary = estimate_ability([Response(item, True), Response(item, True)])
    assert boundary.theta == 4
    assert not boundary.converged


def test_stopping_rule_requires_minimum_length():
    assert should_stop(2, 0.1, min_items=3, max_items=5, target_se=0.3) == (False, "")
    assert should_stop(3, 0.2, min_items=3, max_items=5, target_se=0.3) == (
        True,
        "target_se_reached",
    )
    assert should_stop(5, 0.8, min_items=3, max_items=5, target_se=0.3) == (True, "max_items")


def test_selection_respects_administered_and_exposure_cap():
    items = [
        Item(str(i), str(i), "stem", "fundamentals", ItemParameters(str(i), 1 + i * 0.1, 0, 0))
        for i in range(3)
    ]
    selected = select_next_item(items, 0, {"0"}, {"1": 100}, max_exposure_per_item=100, top_k=1)
    assert selected.item_id == "2"
    assert select_next_item(items, 0, {i.item_id for i in items}, {}, top_k=1) is None
