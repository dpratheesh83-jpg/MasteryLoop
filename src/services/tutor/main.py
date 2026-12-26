"""M4 tutoring HTTP API."""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .engine import TutorAgent

app = FastAPI(title="MasteryLoop Tutor", version="0.6.0")
agent = TutorAgent()


class TutorRequest(BaseModel):
    item: dict
    response: str | None = None
    key: str | None = Field(default=None, pattern="^[A-Fa-f]?$")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "tutor", "provider": "rule"}


@app.post("/tutor/diagnose")
def diagnose(request: TutorRequest) -> dict:
    return agent.run(request.item, request.response, request.key)["diagnosis"]


@app.post("/tutor/explain")
def explain(request: TutorRequest) -> dict:
    return agent.run(request.item, request.response, request.key)
