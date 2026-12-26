"""HTTP wrapper around the pure IRT ability estimator."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI
from pydantic import BaseModel, Field

from mastery_domain import ItemParameters, Response, estimate_ability

app = FastAPI(title="MasteryLoop Ability Estimator", version="0.6.0")


class ItemInput(BaseModel):
    item_id: str
    a: float = Field(gt=0)
    b: float
    c: float = Field(default=0.0, ge=0, lt=1)


class ResponseInput(BaseModel):
    item: ItemInput
    correct: bool


class EstimateRequest(BaseModel):
    responses: list[ResponseInput]
    initial_theta: float = 0.0


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "ability_estimator"}


@app.post("/estimate")
def estimate(request: EstimateRequest) -> dict:
    responses = [
        Response(ItemParameters(row.item.item_id, row.item.a, row.item.b, row.item.c), row.correct)
        for row in request.responses
    ]
    if not responses:
        return {"error": "responses must not be empty"}
    result = estimate_ability(responses, request.initial_theta)
    return {**asdict(result), "responses": len(responses)}
