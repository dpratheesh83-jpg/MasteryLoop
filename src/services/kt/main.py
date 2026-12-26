"""Mastery API backed by the KT store (in-memory reference mode)."""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from masteryloop_ml.kt.mastery import skill_map, weakest_skills
from masteryloop_ml.kt.store import InMemoryMasteryStore, MasteryRecord

app = FastAPI(title="MasteryLoop Mastery API", version="0.6.0")
store = InMemoryMasteryStore()
PREREQ_MAP: dict[str, list[str]] = {}


class MasteryUpdate(BaseModel):
    learner_id: str
    skill_id: str
    estimate: float = Field(ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    n_responses: int = Field(default=0, ge=0)
    model_version: str = "manual-v1"


class InteractionUpdate(BaseModel):
    learner_id: str
    skill_id: str
    correct: bool


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "kt", "mastery_records": len(store.records)}


@app.post("/mastery/update")
def update_mastery(request: MasteryUpdate) -> dict:
    record = MasteryRecord(
        request.learner_id,
        request.skill_id,
        request.estimate,
        request.confidence,
        request.n_responses,
        request.model_version,
    )
    store.set(record)
    return record.to_dict()


@app.post("/mastery/interaction")
def apply_interaction(request: InteractionUpdate) -> dict:
    return store.apply(request.learner_id, request.skill_id, request.correct).to_dict()


@app.get("/mastery/{learner_id}")
def learner_mastery(learner_id: str) -> dict:
    return {
        "learner_id": learner_id,
        "skills": [row.to_dict() for row in store.list_for_learner(learner_id)],
    }


@app.get("/mastery/map/{learner_id}")
def mastery_map(learner_id: str) -> dict:
    mastery = {row.skill_id: row.to_dict() for row in store.list_for_learner(learner_id)}
    rows = skill_map(mastery, PREREQ_MAP)
    return {"learner_id": learner_id, "skills": rows, "weakest_skills": weakest_skills(rows)}


@app.post("/mastery/prerequisites")
def set_prerequisites(prerequisites: dict[str, list[str]]) -> dict:
    PREREQ_MAP.update(
        {str(key): [str(value) for value in values] for key, values in prerequisites.items()}
    )
    return {"prerequisites": PREREQ_MAP}
