from collections.abc import Callable
from typing import Protocol
from uuid import UUID

from redis import Redis


class JobQueue(Protocol):
    def enqueue(self, job_id: UUID) -> None: ...


class RqJobQueue:
    def __init__(self, redis_url: str, name: str, timeout_s: int, max_retries: int) -> None:
        from rq import Queue

        self._queue = Queue(name, connection=Redis.from_url(redis_url))
        self._timeout = timeout_s
        self._retries = max_retries

    def enqueue(self, job_id: UUID) -> None:
        from rq import Retry

        # rq job id = our job id, so a double submit of the same job cannot queue it twice.
        self._queue.enqueue(
            "app.workers.tasks.process_job",
            str(job_id),
            job_id=str(job_id),
            job_timeout=self._timeout,
            retry=Retry(max=self._retries, interval=[10, 60, 300][: self._retries]) if self._retries else None,
            result_ttl=86400,
            failure_ttl=7 * 86400,
        )


class InlineJobQueue:
    """Runs the job in-process at enqueue time; used by the CLI and tests."""

    def __init__(self) -> None:
        self.handler: Callable[[UUID], None] | None = None
        self.enqueued: list[UUID] = []

    def enqueue(self, job_id: UUID) -> None:
        self.enqueued.append(job_id)
        if self.handler is not None:
            self.handler(job_id)
