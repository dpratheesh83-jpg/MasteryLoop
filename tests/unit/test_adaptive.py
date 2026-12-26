from mastery_domain import Item, ItemParameters
from masteryloop.adaptive import AdaptiveSession


def make_items(count=5):
    return [
        Item(
            str(i), str(i), "stem", "fundamentals", ItemParameters(str(i), 1.2, i * 0.2 - 0.4, 0.1)
        )
        for i in range(count)
    ]


def test_adaptive_session_administers_each_item_once_and_stops():
    session = AdaptiveSession(make_items(), "learner", min_items=2, max_items=3, seed=3)
    seen = []
    for _ in range(3):
        item = session.next_item()
        assert item is not None
        seen.append(item.item_id)
        session.submit_response(item.item_id, True if len(seen) % 2 else False)
    assert session.stop_reason == "max_items"
    assert len(set(seen)) == 3
    assert session.next_item() is None
    assert session.finish()["items_administered"] == 3


def test_adaptive_session_rejects_out_of_order_response():
    session = AdaptiveSession(make_items(), "learner", min_items=1, max_items=2)
    try:
        session.submit_response("0", True)
    except ValueError:
        pass
    else:
        raise AssertionError("out-of-order response was accepted")
