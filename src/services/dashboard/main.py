"""M5 dashboard API plus M6 monitoring endpoints."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from masteryloop.monitoring import bank_health_report, drift_report
from masteryloop_ml.kt.mastery import skill_map
from services.kt.main import PREREQ_MAP, store

from .metrics import class_summary, learner_summary

# The dashboard reads the same in-memory store as the KT reference API when
# deployed together. Database-backed deployments can inject a repository here.
app = FastAPI(title="MasteryLoop Dashboard", version="0.6.0")

CLASS_LEARNERS: dict[str, list[str]] = {}


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "dashboard"}


@app.get("/learners/{learner_id}/summary")
def learner_dashboard(learner_id: str) -> dict:
    rows = store.list_for_learner(learner_id)
    if not rows:
        raise HTTPException(status_code=404, detail="no mastery data for learner")
    mastery = {row.skill_id: row.to_dict() for row in rows}
    return {
        "learner_id": learner_id,
        **learner_summary(rows),
        "skill_map": skill_map(mastery, PREREQ_MAP),
    }


@app.get("/classes/{class_id}/summary")
def class_dashboard(class_id: str) -> dict:
    learner_ids = CLASS_LEARNERS.get(class_id, [])
    if not learner_ids:
        raise HTTPException(status_code=404, detail="class roster not found")
    learners = {learner_id: store.list_for_learner(learner_id) for learner_id in learner_ids}
    return {"class_id": class_id, **class_summary(learners)}


@app.post("/classes/{class_id}/roster")
def set_roster(class_id: str, learner_ids: list[str]) -> dict:
    CLASS_LEARNERS[class_id] = [str(value) for value in learner_ids]
    return {"class_id": class_id, "learner_ids": CLASS_LEARNERS[class_id]}


class DriftInput(BaseModel):
    reference: dict[str, list[float]]
    current: dict[str, list[float]]


class BankInput(BaseModel):
    items: list[dict]


@app.post("/monitoring/drift")
def monitoring_drift(request: DriftInput) -> dict:
    return drift_report(request.reference, request.current)


@app.post("/monitoring/bank-health")
def monitoring_bank_health(request: BankInput) -> dict:
    return bank_health_report(request.items)
