"""HTTP wrapper for exposure-controlled item selection."""

from __future__ import annotations

import random
from dataclasses import asdict

from fastapi import FastAPI
from pydantic import BaseModel, Field

from mastery_domain import Item, ItemParameters, select_next_item

app = FastAPI(title="MasteryLoop Item Selector", version="0.6.0")


class Candidate(BaseModel):
    item_id: str
    a: float = Field(gt=0)
    b: float
    c: float = Field(default=0.0, ge=0, lt=1)
    content_area: str = "fundamentals"


class SelectRequest(BaseModel):
    candidates: list[Candidate]
    current_theta: float = 0.0
    administered_ids: list[str] = []
    exposure_counts: dict[str, int] = {}
    max_exposure_per_item: int = 100
    top_k: int = Field(default=5, ge=1)
    needed_content_area: str | None = None
    seed: int = 42


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "item_selector"}


@app.post("/select")
def select(request: SelectRequest) -> dict:
    candidates = [
        Item(
            item_id=row.item_id,
            item_code=row.item_id,
            stem="",
            content_area=row.content_area,
            parameters=ItemParameters(row.item_id, row.a, row.b, row.c),
        )
        for row in request.candidates
    ]
    item = select_next_item(
        candidates,
        request.current_theta,
        set(request.administered_ids),
        request.exposure_counts,
        request.max_exposure_per_item,
        request.top_k,
        request.needed_content_area,
        random.Random(request.seed),
    )
    return {"item": asdict(item) if item else None, "bank_exhausted": item is None}
