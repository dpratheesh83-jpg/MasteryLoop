"""At-least-once Redis Stream consumer for mastery updates."""

from __future__ import annotations

from masteryloop_common.events import (
    GROUP_KT_UPDATER,
    INTERACTION_STREAM_KEY,
    InteractionEvent,
    setup_stream_consumer_groups,
)
from masteryloop_ml.kt.store import InMemoryMasteryStore


class InteractionConsumer:
    def __init__(
        self,
        redis_client,
        store: InMemoryMasteryStore | None = None,
        stream_key: str = INTERACTION_STREAM_KEY,
    ):
        self.redis = redis_client
        self.store = store or InMemoryMasteryStore()
        self.stream_key = stream_key
        self.applied: set[str] = set()

    async def consume_once(self, block: int = 1000, count: int = 10) -> int:
        await setup_stream_consumer_groups(self.redis, self.stream_key, [GROUP_KT_UPDATER])
        response = await self.redis.xreadgroup(
            GROUP_KT_UPDATER, "kt-updater-1", {self.stream_key: ">"}, count=count, block=block
        )
        processed = 0
        for _stream, entries in response or []:
            for entry_id, data in entries:
                event = InteractionEvent.from_redis_dict(data)
                idempotency_key = event.event_id or str(event.interaction_id or entry_id)
                if idempotency_key not in self.applied:
                    skills = event.skill_ids or [event.item_id]
                    for skill_id in skills:
                        self.store.apply(str(event.learner_id), str(skill_id), bool(event.correct))
                    self.applied.add(idempotency_key)
                    processed += 1
                await self.redis.xack(self.stream_key, GROUP_KT_UPDATER, entry_id)
        return processed

    async def run(self) -> None:
        while True:
            await self.consume_once()
