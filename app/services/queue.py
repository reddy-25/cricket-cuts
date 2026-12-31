from collections.abc import Callable
from datetime import UTC, datetime
from typing import Protocol
from uuid import UUID

from redis import Redis

_HEARTBEAT_S = 300


class JobQueue(Protocol):
    def enqueue(self, job_id: UUID) -> None: ...

    def is_active(self, job_id: UUID) -> bool:
        """True while the queue still owns the job (waiting, scheduled for retry, or running with a live worker)."""
        ...


class RqJobQueue:
    def __init__(self, redis_url: str, name: str, timeout_s: int, max_retries: int) -> None:
        from rq import Queue

        self._redis = Redis.from_url(redis_url)
        self._queue = Queue(name, connection=self._redis)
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

    def is_active(self, job_id: UUID) -> bool:
        from rq.exceptions import NoSuchJobError
        from rq.job import Job, JobStatus

        try:
            job = Job.fetch(str(job_id), connection=self._redis)
        except NoSuchJobError:
            return False
        status = job.get_status(refresh=True)
        if status in (JobStatus.QUEUED, JobStatus.SCHEDULED, JobStatus.DEFERRED):
            return True
        if status == JobStatus.STARTED:
            # A work-horse heartbeats while it runs; a silent one died with the job (OOM, host restart).
            beat = job.last_heartbeat
            return beat is not None and (datetime.now(UTC) - beat.replace(tzinfo=UTC)).total_seconds() < _HEARTBEAT_S
        return False


class InlineJobQueue:
    """Runs the job in-process at enqueue time; used by the CLI and tests."""

    def __init__(self) -> None:
        self.handler: Callable[[UUID], None] | None = None
        self.enqueued: list[UUID] = []

    def enqueue(self, job_id: UUID) -> None:
        self.enqueued.append(job_id)
        if self.handler is not None:
            self.handler(job_id)

    def is_active(self, job_id: UUID) -> bool:
        return False  # runs synchronously, so nothing is ever in flight between calls
