"""Write promoted item calibrations back to PostgreSQL with an audit trail."""

from __future__ import annotations

import argparse

import joblib
import pandas as pd
from sqlalchemy import select


def apply_calibrations(session, items: pd.DataFrame, param_version: int = 1) -> int:
    """Update matching ``items.item_code`` rows and append parameter history."""
    from masteryloop_common.db.models import Item, ItemParamHistory

    updated = 0
    for row in items.itertuples(index=False):
        item = session.scalar(select(Item).where(Item.item_code == str(row.problem_id)))
        if item is None:
            continue
        item.a = float(row.a)
        item.b = float(row.b)
        item.c = float(getattr(row, "c", 0.0) or 0.0)
        item.param_version = int(param_version)
        session.add(
            ItemParamHistory(
                item_id=item.id,
                version=int(param_version),
                a=float(row.a),
                b=float(row.b),
                c=float(getattr(row, "c", 0.0) or 0.0),
                n_responses=int(row.n_responses),
            )
        )
        updated += 1
    session.commit()
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="artifacts/champion.joblib")
    args = parser.parse_args()
    bundle = joblib.load(args.model)
    from masteryloop_common.db.base import SessionLocal

    with SessionLocal() as session:
        count = apply_calibrations(session, bundle["items"], bundle.get("param_version", 1))
    print(f"updated {count} items")


if __name__ == "__main__":
    main()
