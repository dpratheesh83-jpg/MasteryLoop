"""Small mastery repository interfaces used by APIs and the stream consumer."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .bkt_baseline import BktParams, update
from .mastery import confidence


@dataclass
class MasteryRecord:
    learner_id: str
    skill_id: str
    estimate: float
    confidence: float
    n_responses: int = 0
    model_version: str = "bkt-v1"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class InMemoryMasteryStore:
    records: dict[tuple[str, str], MasteryRecord] | None = None

    def __post_init__(self) -> None:
        if self.records is None:
            self.records = {}

    def get(self, learner_id: str, skill_id: str) -> MasteryRecord | None:
        return self.records.get((str(learner_id), str(skill_id)))

    def list_for_learner(self, learner_id: str) -> list[MasteryRecord]:
        return [
            record for (learner, _), record in self.records.items() if learner == str(learner_id)
        ]

    def set(self, record: MasteryRecord) -> MasteryRecord:
        self.records[(record.learner_id, record.skill_id)] = record
        return record

    def apply(
        self, learner_id: str, skill_id: str, correct: bool, params: BktParams | None = None
    ) -> MasteryRecord:
        key = (str(learner_id), str(skill_id))
        previous = self.get(*key)
        params = params or BktParams()
        if previous is None:
            estimate = update(params.p_init, correct, params)
            n_responses = 1
        else:
            estimate = update(previous.estimate, correct, params)
            n_responses = previous.n_responses + 1
        record = MasteryRecord(
            str(learner_id),
            str(skill_id),
            estimate,
            confidence(n_responses),
            n_responses,
            "bkt-v1",
        )
        self.set(record)
        return record
