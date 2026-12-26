import pytest

from masteryloop_ml.kt.bkt_baseline import (
    BktParams,
    fit,
    posterior,
    predict,
    sequence_predictions,
    update,
)
from masteryloop_ml.kt.encoding import PAD, encode_interaction, encode_sequence
from masteryloop_ml.kt.evaluate import compare
from masteryloop_ml.kt.mastery import confidence, decay, is_mastered, readiness, weakest_skills


def test_encoding_never_contains_current_answer():
    interactions, next_items, targets = encode_sequence(
        [0, 1, 0], [True, False, True], n_items=2, max_len=5
    )
    assert interactions[0] == PAD
    assert interactions[-3] == PAD  # first position has no previous interaction
    assert encode_interaction(1, True, 2) != encode_interaction(1, False, 2)
    assert targets[-1] == 1


def test_bkt_update_observes_before_learning():
    params = BktParams(p_init=0.5, p_transit=0.1, p_guess=0.2, p_slip=0.1)
    assert predict(0.5, params) == pytest.approx(0.55)
    expected_posterior = posterior(0.5, True, params)
    assert update(0.5, True, params) == pytest.approx(
        expected_posterior + (1 - expected_posterior) * 0.1
    )
    predictions, final = sequence_predictions([True, False], params)
    assert len(predictions) == 2
    assert 0 <= final <= 1


def test_bkt_fit_respects_guess_and_slip_bounds():
    params = fit([[True, False, True, False], [False, True, False]], iterations=4)
    assert 0.01 <= params.p_guess <= 0.30
    assert 0.01 <= params.p_slip <= 0.30


def test_dual_gates_require_both_auc_and_lift():
    labels = [0, 1, 0, 1]
    report = compare(labels, [0.2, 0.8, 0.3, 0.7], [0.1, 0.9, 0.2, 0.8])
    assert not report["passes"]  # lift is zero despite high AUC
    assert report["recommendation"].startswith("ship BKT")
    report = compare(labels, [0.8, 0.2, 0.7, 0.3], [0.01, 0.99, 0.01, 0.99])
    assert report["passes"]


def test_mastery_decay_confidence_and_locked_readiness():
    assert decay(0.9, 0) == 0.9
    assert 0.5 < decay(0.9, 30) < 0.9
    assert confidence(0) == 0
    assert confidence(100) > confidence(2)
    assert not is_mastered(0.95, 0.2)
    rows = {"a": {"estimate": 0.9, "confidence": 0.9}}
    result = readiness("b", {"b": ["a"]}, rows)
    assert result["ready"]
    result = readiness("b", {"b": ["a"]}, {})
    assert result["state"] == "locked"
    assert weakest_skills([{"skill_id": "b", "state": "locked", "estimate": 0.1}]) == []
