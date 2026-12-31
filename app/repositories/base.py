from datetime import datetime
from typing import Any, Protocol
from uuid import UUID

from app.models.events import Chapter, EventType
from app.models.job import Job, JobStatus, Stage


class JobRepository(Protocol):
    def add(self, job: Job) -> Job: ...

    def get(self, job_id: UUID) -> Job: ...

    def recent(self, limit: int = 50) -> list[Job]: ...

    def transition(self, job_id: UUID, dst: JobStatus, **fields: Any) -> Job:
        """Atomically move a job to `dst` if the state machine allows it from the job's current status.

        Raises NotFoundError or InvalidTransitionError. Two workers racing for the same queued job: exactly
        one wins the QUEUED -> RUNNING transition.
        """
        ...

    def set_progress(self, job_id: UUID, stage: Stage, progress: float) -> Job: ...

    def stale_running(self, older_than: datetime) -> list[Job]:
        """RUNNING jobs whose row has not been touched since `older_than` (no progress, no heartbeat)."""
        ...


class EventRepository(Protocol):
    def replace_for_job(self, job_id: UUID, chapters: list[Chapter]) -> None: ...

    def list_for_job(self, job_id: UUID, event_type: EventType | None = None) -> list[Chapter]: ...
