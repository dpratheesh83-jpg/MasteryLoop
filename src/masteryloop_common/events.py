"""Redis Stream event contracts.

Decouples interaction capture from asynchronous downstream consumers. One
stream (``masteryloop:interactions``) fans out to independent consumer groups,
so a slow mastery refresh or dashboard projection never blocks or loses a
learner's answer.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field
from redis.asyncio import Redis
from redis.exceptions import ResponseError

INTERACTION_STREAM_KEY = "masteryloop:interactions"

GROUP_KT_UPDATER = "group:kt_updater"
GROUP_LIVE_DASHBOARDS = "group:live_dashboards"
GROUP_INTEGRITY_SCANNER = "group:integrity_scanner"
GROUP_TUTOR = "group:tutor"

CONSUMER_GROUPS = [
    GROUP_KT_UPDATER,
    GROUP_LIVE_DASHBOARDS,
    GROUP_INTEGRITY_SCANNER,
    GROUP_TUTOR,
]


class InteractionEvent(BaseModel):
    """Contract for an interaction published onto the stream."""

    model_config = ConfigDict(extra="ignore")

    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    interaction_id: int | None = None
    learner_id: uuid.UUID
    item_id: uuid.UUID
    session_id: uuid.UUID | None = None
    skill_ids: list[uuid.UUID] = Field(default_factory=list)
    response: str | None = None
    correct: bool | None = None
    latency_ms: int | None = None
    theta_at_admin: float | None = None
    scored: bool = True
    pilot: bool = False
    shown_at: datetime
    responded_at: datetime | None = None

    def to_redis_dict(self) -> dict[str, str]:
        """Flat string-to-string dict for Redis ``XADD``."""
        return {
            "event_id": self.event_id,
            "interaction_id": "" if self.interaction_id is None else str(self.interaction_id),
            "learner_id": str(self.learner_id),
            "item_id": str(self.item_id),
            "session_id": str(self.session_id) if self.session_id else "",
            "skill_ids": json.dumps([str(s) for s in self.skill_ids]),
            "response": self.response if self.response is not None else "",
            "correct": "" if self.correct is None else ("true" if self.correct else "false"),
            "latency_ms": str(self.latency_ms) if self.latency_ms is not None else "",
            "theta_at_admin": str(self.theta_at_admin) if self.theta_at_admin is not None else "",
            "scored": "true" if self.scored else "false",
            "pilot": "true" if self.pilot else "false",
            "shown_at": self.shown_at.isoformat(),
            "responded_at": self.responded_at.isoformat() if self.responded_at else "",
        }

    @classmethod
    def from_redis_dict(cls, data: dict[str | bytes, str | bytes]) -> InteractionEvent:
        """Rebuild a validated event from a stream entry (bytes or str)."""
        decoded: dict[str, str] = {}
        for k, v in data.items():
            key = k.decode("utf-8") if isinstance(k, bytes) else str(k)
            val = v.decode("utf-8") if isinstance(v, bytes) else str(v)
            decoded[key] = val

        def parse_bool(val: str, default: bool | None = None) -> bool | None:
            if not val:
                return default
            return val.lower() in ("true", "1")

        def parse_uuid(val: str) -> uuid.UUID | None:
            return uuid.UUID(val) if val else None

        def parse_int(val: str) -> int | None:
            return int(val) if val else None

        def parse_float(val: str) -> float | None:
            return float(val) if val else None

        skill_ids = [uuid.UUID(s) for s in json.loads(decoded.get("skill_ids", "[]"))]
        return cls(
            event_id=decoded.get("event_id", str(uuid.uuid4())),
            interaction_id=parse_int(decoded.get("interaction_id", "")),
            learner_id=uuid.UUID(decoded["learner_id"]),
            item_id=uuid.UUID(decoded["item_id"]),
            session_id=parse_uuid(decoded.get("session_id", "")),
            skill_ids=skill_ids,
            response=decoded.get("response") or None,
            correct=parse_bool(decoded.get("correct", "")),
            latency_ms=parse_int(decoded.get("latency_ms", "")),
            theta_at_admin=parse_float(decoded.get("theta_at_admin", "")),
            scored=parse_bool(decoded.get("scored", "true"), True),
            pilot=parse_bool(decoded.get("pilot", "false"), False),
            shown_at=datetime.fromisoformat(decoded["shown_at"]),
            responded_at=(
                datetime.fromisoformat(decoded["responded_at"])
                if decoded.get("responded_at")
                else None
            ),
        )


class InteractionStreamProducer:
    """Async producer for the interaction stream."""

    def __init__(self, redis_client: Redis, stream_key: str = INTERACTION_STREAM_KEY) -> None:
        self.redis = redis_client
        self.stream_key = stream_key

    async def publish(self, event: InteractionEvent) -> str:
        entry_id = await self.redis.xadd(
            self.stream_key, event.to_redis_dict(), maxlen=200000, approximate=True
        )
        return entry_id.decode("utf-8") if isinstance(entry_id, bytes) else str(entry_id)


async def setup_stream_consumer_groups(
    redis_client: Redis,
    stream_key: str = INTERACTION_STREAM_KEY,
    groups: list[str] | None = None,
) -> None:
    """Idempotently create the consumer groups (and the stream if absent)."""
    for group in groups or CONSUMER_GROUPS:
        try:
            await redis_client.xgroup_create(
                name=stream_key, groupname=group, id="0", mkstream=True
            )
        except ResponseError as exc:
            if "BUSYGROUP" in str(exc):
                continue
            raise
