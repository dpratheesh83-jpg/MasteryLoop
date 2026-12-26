"""Small item-bank repository API; PostgreSQL deployments can replace the store."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="MasteryLoop Item Bank", version="0.6.0")


class ItemInput(BaseModel):
    item_code: str
    stem_md: str
    key: str = Field(pattern="^[A-F]$")
    skill_ids: list[str] = Field(min_length=1, max_length=3)
    options: dict = {}
    content_area: str = "fundamentals"
    a: float | None = Field(default=None, gt=0)
    b: float | None = None
    c: float | None = Field(default=0.0, ge=0, lt=1)


ITEMS: dict[str, dict] = {}


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "item_bank", "items": len(ITEMS)}


@app.post("/items", status_code=201)
def create_item(item: ItemInput) -> dict:
    if item.item_code in ITEMS:
        raise HTTPException(status_code=409, detail="item_code already exists")
    row = item.model_dump()
    row.update({"state": "draft", "origin": "human", "param_version": 0, "exposure_count": 0})
    ITEMS[item.item_code] = row
    return row


@app.get("/items")
def list_items(state: str | None = None) -> list[dict]:
    return [row for row in ITEMS.values() if state is None or row["state"] == state]


@app.get("/items/{item_code}")
def get_item(item_code: str) -> dict:
    if item_code not in ITEMS:
        raise HTTPException(status_code=404, detail="item not found")
    return ITEMS[item_code]
