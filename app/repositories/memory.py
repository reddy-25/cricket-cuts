import threading
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from app.core.errors import NotFoundError
from app.models.events import Chapter, EventType
from app.models.job import Job, JobStatus, Stage, ensure_transition


class InMemoryJobRepository:
    def __init__(self) -> None:
        self._jobs: dict[UUID, Job] = {}
        self._lock = threading.Lock()

    def add(self, job: Job) -> Job:
        with self._lock:
            self._jobs[job.id] = job
        return job

    def get(self, job_id: UUID) -> Job:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise NotFoundError(f"job {job_id} not found") from None

    def recent(self, limit: int = 50) -> list[Job]:
        return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)[:limit]

    def transition(self, job_id: UUID, dst: JobStatus, **fields: Any) -> Job:
        with self._lock:
            job = self.get(job_id)
            ensure_transition(job.status, dst)
            job = job.model_copy(update={**fields, "status": dst, "updated_at": datetime.now(UTC)})
            self._jobs[job_id] = job
            return job

    def set_progress(self, job_id: UUID, stage: Stage, progress: float) -> Job:
        with self._lock:
            job = self.get(job_id).model_copy(
                update={"stage": stage, "progress": progress, "updated_at": datetime.now(UTC)}
            )
            self._jobs[job_id] = job
            return job

    def stale_running(self, older_than: datetime) -> list[Job]:
        return [j for j in self._jobs.values() if j.status == JobStatus.RUNNING and j.updated_at < older_than]


class InMemoryEventRepository:
    def __init__(self) -> None:
        self._events: dict[UUID, list[Chapter]] = {}

    def replace_for_job(self, job_id: UUID, chapters: list[Chapter]) -> None:
        self._events[job_id] = list(chapters)

    def list_for_job(self, job_id: UUID, event_type: EventType | None = None) -> list[Chapter]:
        return [c for c in self._events.get(job_id, []) if event_type is None or c.type == event_type]
