from fastapi.testclient import TestClient

from services.ability_estimator.main import app as ability_app
from services.learner_api.main import app as learner_app
from services.tutor.main import app as tutor_app


def test_health_and_ability_api():
    client = TestClient(ability_app)
    assert client.get("/health").status_code == 200
    response = client.post(
        "/estimate",
        json={
            "responses": [
                {"item": {"item_id": "i", "a": 1, "b": 0, "c": 0}, "correct": True},
                {"item": {"item_id": "i", "a": 1, "b": 0, "c": 0}, "correct": False},
            ]
        },
    )
    assert response.status_code == 200
    assert "theta" in response.json()


def test_learner_adaptive_api_flow():
    client = TestClient(learner_app)
    created = client.post(
        "/sessions", json={"learner_id": "api-learner", "min_items": 1, "max_items": 2}
    ).json()
    session_id = created["session_id"]
    item = client.get(f"/sessions/{session_id}/next").json()["item"]
    assert item is not None
    response = client.post(
        f"/sessions/{session_id}/responses", json={"item_id": item["item_id"], "correct": True}
    )
    assert response.status_code == 200
    assert client.get("/health").json()["status"] == "ok"


def test_tutor_api():
    client = TestClient(tutor_app)
    response = client.post(
        "/tutor/diagnose",
        json={
            "item": {"key": "B", "options": {"A": {"misconception": "wrong operation"}}},
            "response": "A",
        },
    )
    assert response.status_code == 200
    assert response.json()["correct"] is False
