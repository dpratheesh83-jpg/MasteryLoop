"""Learner API with an offline adaptive-session reference implementation."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from mastery_domain import Item, ItemParameters
from masteryloop.adaptive import AdaptiveSession

app = FastAPI(title="MasteryLoop Learner API", version="0.6.0")


def demo_items() -> list[Item]:
    items = []
    for index in range(12):
        item_id = f"demo-{index + 1:02d}"
        items.append(
            Item(
                item_id=item_id,
                item_code=item_id,
                stem=f"Demo algebra item {index + 1}",
                content_area=["fundamentals", "application", "analysis"][index % 3],
                parameters=ItemParameters(
                    item_id, a=1.0 + (index % 4) * 0.25, b=-1.5 + index * 0.25, c=0.1
                ),
                skill_ids=[f"skill-{index % 4}"],
                options={"A": {"text": "Option A"}, "B": {"text": "Option B"}},
            )
        )
    return items


class CreateSession(BaseModel):
    learner_id: str
    item_ids: list[str] | None = None
    min_items: int = Field(default=3, ge=1)
    max_items: int = Field(default=8, ge=1)


class SubmitResponse(BaseModel):
    item_id: str
    correct: bool
    response: str | None = None


SESSIONS: dict[str, AdaptiveSession] = {}


def _item_dict(item: Item) -> dict:
    return {
        "item_id": item.item_id,
        "item_code": item.item_code,
        "stem": item.stem,
        "content_area": item.content_area,
        "skill_ids": item.skill_ids,
        "options": item.options,
        "parameters": asdict(item.parameters) if item.parameters else None,
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "learner_api", "sessions": len(SESSIONS)}


@app.post("/sessions", status_code=201)
def create_session(request: CreateSession) -> dict:
    if request.max_items < request.min_items:
        raise HTTPException(status_code=422, detail="max_items must be >= min_items")
    available = demo_items()
    if request.item_ids:
        by_id = {item.item_id: item for item in available}
        try:
            available = [by_id[item_id] for item_id in request.item_ids]
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"unknown item {exc.args[0]}") from exc
    session = AdaptiveSession(
        items=available,
        learner_id=request.learner_id,
        min_items=request.min_items,
        max_items=request.max_items,
        seed=42,
    )
    SESSIONS[session.session_id] = session
    return {"session_id": session.session_id, "learner_id": session.learner_id, "status": "active"}


@app.get("/sessions/{session_id}/next")
def next_item(session_id: str) -> dict:
    session = SESSIONS.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    item = session.next_item()
    return {
        "session_id": session_id,
        "item": _item_dict(item) if item else None,
        "stop_reason": session.stop_reason,
    }


@app.post("/sessions/{session_id}/responses")
def submit(session_id: str, request: SubmitResponse) -> dict:
    session = SESSIONS.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    try:
        result = session.submit_response(request.item_id, request.correct, request.response)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    result["next_item"] = _item_dict(session.next_item()) if not session.stop_reason else None
    return result


@app.get("/sessions/{session_id}")
def get_session(session_id: str) -> dict:
    session = SESSIONS.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    return (
        session.finish()
        if session.stop_reason
        else {
            "session_id": session_id,
            "learner_id": session.learner_id,
            "theta": session.theta,
            "standard_error": session.standard_error_value,
            "items_administered": len(session.responses),
            "status": "active",
        }
    )
