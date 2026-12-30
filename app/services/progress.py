import asyncio
import json
from collections import defaultdict
from collections.abc import AsyncIterator
from typing import Protocol
from uuid import UUID

import redis
import redis.asyncio as aioredis

from app.models.job import ProgressEvent


class ProgressBus(Protocol):
    def publish(self, event: ProgressEvent) -> None: ...

    def subscribe(self, job_id: UUID) -> AsyncIterator[ProgressEvent]: ...


def _channel(job_id: UUID) -> str:
    return f"cricket-cuts:job:{job_id}"


class RedisProgressBus:
    """Workers publish on a per-job channel; each SSE connection subscribes. Fire-and-forget: the job row
    in Postgres is the source of truth, so a missed message only delays the next update."""

    def __init__(self, url: str) -> None:
        self._url = url
        self._sync = redis.Redis.from_url(url)

    def publish(self, event: ProgressEvent) -> None:
        self._sync.publish(_channel(event.job_id), event.model_dump_json())

    async def subscribe(self, job_id: UUID) -> AsyncIterator[ProgressEvent]:
        client = aioredis.Redis.from_url(self._url)
        pubsub = client.pubsub()
        await pubsub.subscribe(_channel(job_id))
        try:
            async for msg in pubsub.listen():
                if msg.get("type") == "message":
                    yield ProgressEvent.model_validate(json.loads(msg["data"]))
        finally:
            await pubsub.unsubscribe(_channel(job_id))
            await pubsub.aclose()
            await client.aclose()


class InMemoryProgressBus:
    def __init__(self) -> None:
        self.published: list[ProgressEvent] = []
        self._queues: dict[UUID, list[asyncio.Queue[ProgressEvent]]] = defaultdict(list)

    def publish(self, event: ProgressEvent) -> None:
        self.published.append(event)
        for q in self._queues[event.job_id]:
            q.put_nowait(event)

    async def subscribe(self, job_id: UUID) -> AsyncIterator[ProgressEvent]:
        q: asyncio.Queue[ProgressEvent] = asyncio.Queue()
        self._queues[job_id].append(q)
        try:
            while True:
                yield await q.get()
        finally:
            self._queues[job_id].remove(q)
