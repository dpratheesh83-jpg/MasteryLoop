"""Compatibility mastery updater with the original ``params_for`` API."""

from __future__ import annotations

import json

from masteryloop_ml.kt.bkt_baseline import BktParams
from masteryloop_ml.kt.bkt_baseline import update as bkt_update
from masteryloop_ml.kt.mastery import confidence
from masteryloop_ml.kt.store import InMemoryMasteryStore


class MasteryUpdater:
    def __init__(self, bkt_params: dict, sakt=None, model_version: str = "bkt@1"):
        self.bkt_params = bkt_params
        self.sakt = sakt
        self.model_version = model_version
        self.store = InMemoryMasteryStore()

    def params_for(self, skill_id: str) -> BktParams:
        return self.bkt_params.get(str(skill_id), BktParams())

    def apply(self, conn, event: dict) -> list[dict]:
        """Apply one event to every tagged skill and return update rows.

        ``conn`` may be ``None`` for the in-memory reference store. A SQLAlchemy
        connection is supported for deployments that use the original API.
        """
        rows = []
        for skill_id in event["skill_ids"]:
            params = self.params_for(skill_id)
            if conn is None:
                record = self.store.apply(
                    event["learner_id"], skill_id, bool(event["correct"]), params
                )
                rows.append(record.to_dict())
                continue
            import sqlalchemy as sa

            current = (
                conn.execute(
                    sa.text(
                        "SELECT estimate, n_responses FROM mastery WHERE learner_id = :l AND skill_id = :s"
                    ),
                    {"l": event["learner_id"], "s": skill_id},
                )
                .mappings()
                .first()
            )
            prior = float(current["estimate"]) if current else params.p_init
            n = int(current["n_responses"]) + 1 if current else 1
            estimate = bkt_update(prior, bool(event["correct"]), params)
            if self.sakt is not None:
                try:
                    estimate = float(self.sakt.mastery_for(event["learner_id"], skill_id))
                except Exception:
                    pass
            conn.execute(
                sa.text(
                    "INSERT INTO mastery (learner_id, skill_id, estimate, confidence, n_responses, model_version) "
                    "VALUES (:learner, :skill, :estimate, :confidence, :n, :version) "
                    "ON CONFLICT (learner_id, skill_id) DO UPDATE SET estimate = EXCLUDED.estimate, "
                    "confidence = EXCLUDED.confidence, n_responses = EXCLUDED.n_responses, model_version = EXCLUDED.model_version"
                ),
                {
                    "learner": event["learner_id"],
                    "skill": skill_id,
                    "estimate": estimate,
                    "confidence": confidence(n),
                    "n": n,
                    "version": self.model_version,
                },
            )
            rows.append(
                {
                    "skill_id": skill_id,
                    "estimate": estimate,
                    "confidence": confidence(n),
                    "n_responses": n,
                }
            )
        return rows


def mastery_payload(rows) -> str:
    return json.dumps(rows, default=float)
