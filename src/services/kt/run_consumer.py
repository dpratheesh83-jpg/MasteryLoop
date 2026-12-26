"""Run the Redis KT consumer (requires Redis and the platform settings)."""

from __future__ import annotations

import asyncio

from redis.asyncio import Redis

from masteryloop_common.config import get_settings

from .consumer import InteractionConsumer


async def main() -> None:
    settings = get_settings()
    redis = Redis.from_url(settings.REDIS_URL, decode_responses=False)
    consumer = InteractionConsumer(redis)
    try:
        await consumer.run()
    finally:
        await redis.aclose()


if __name__ == "__main__":
    asyncio.run(main())
