from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO, Literal
from uuid import UUID, uuid4

from app.core.logging import get_logger
from app.models.events import Chapter, EventType
from app.models.job import Job, JobStatus, ProgressEvent
from app.repositories.base import EventRepository, JobRepository
from app.services.progress import ProgressBus
from app.services.queue import JobQueue
from app.services.storage import Artifact, Storage


class JobService:
    """Use cases the API exposes: submit, inspect, cancel and retry highlight jobs."""

    def __init__(
        self,
        jobs: JobRepository,
        events: EventRepository,
        queue: JobQueue,
        storage: Storage,
        bus: ProgressBus,
        max_upload_bytes: int,
    ) -> None:
        self._jobs = jobs
        self._events = events
        self._queue = queue
        self._storage = storage
        self._bus = bus
        self._max_upload = max_upload_bytes
        self._log = get_logger(__name__)

    def submit_upload(self, stream: BinaryIO, filename: str) -> Job:
        path, sha = self._storage.save_upload(stream, filename, self._max_upload)
        return self._create(path, sha, filename)

    def submit_file(self, src: Path) -> Job:
        path, sha = self._storage.import_file(src)
        return self._create(path, sha, src.name)

    def _create(self, path: str, sha: str, filename: str) -> Job:
        now = datetime.now(UTC)
        job = self._jobs.add(
            Job(
                id=uuid4(),
                status=JobStatus.QUEUED,
                input_path=path,
                input_sha256=sha,
                original_filename=filename,
                created_at=now,
                updated_at=now,
            )
        )
        self._log.info("job_submitted", job_id=str(job.id), sha=sha[:12], filename=filename)
        self._queue.enqueue(job.id)
        return job

    def get(self, job_id: UUID) -> Job:
        return self._jobs.get(job_id)

    def recent(self, limit: int = 50) -> list[Job]:
        return self._jobs.recent(limit)

    def artifact(self, job_id: UUID, kind: Literal["highlights", "chapters"]) -> Artifact | None:
        job = self._jobs.get(job_id)
        ref = job.highlights_path if kind == "highlights" else job.chapters_path
        return self._storage.locate(ref) if ref else None

    def events(self, job_id: UUID, event_type: EventType | None = None) -> list[Chapter]:
        self._jobs.get(job_id)
        return self._events.list_for_job(job_id, event_type)

    def cancel(self, job_id: UUID) -> Job:
        job = self._jobs.transition(job_id, JobStatus.CANCELLED)
        self._bus.publish(ProgressEvent(job_id=job.id, status=job.status, stage=job.stage, progress=job.progress))
        return job

    def retry(self, job_id: UUID) -> Job:
        job = self._jobs.transition(job_id, JobStatus.QUEUED, error=None)
        self._queue.enqueue(job.id)
        return job
