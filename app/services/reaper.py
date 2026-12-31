from datetime import UTC, datetime, timedelta
from uuid import UUID

from app.core.errors import InvalidTransitionError
from app.core.logging import get_logger
from app.models.job import JobStatus, ProgressEvent
from app.repositories.base import JobRepository
from app.services.progress import ProgressBus
from app.services.queue import JobQueue


class StaleJobReaper:
    """Requeues jobs stuck in RUNNING that the queue no longer owns.

    RQ already reclaims a job whose work-horse was killed when it retries it, but if RQ itself lost the job
    (Redis flushed, a retry dropped, the host rebooted mid-run) the row would stay RUNNING forever. A job is
    stale when its row has not moved for `stale_after` (progress updates touch it every few seconds, even
    inside long stages) and the queue reports it is neither waiting nor held by a live worker. Requeueing is
    safe because stages are cached: the next attempt resumes where the last one stopped.
    """

    def __init__(self, jobs: JobRepository, queue: JobQueue, bus: ProgressBus, stale_after: timedelta) -> None:
        self._jobs = jobs
        self._queue = queue
        self._bus = bus
        self._stale_after = stale_after
        self._log = get_logger(__name__)

    def reap(self, now: datetime | None = None) -> list[UUID]:
        cutoff = (now or datetime.now(UTC)) - self._stale_after
        reaped: list[UUID] = []
        for job in self._jobs.stale_running(cutoff):
            if self._queue.is_active(job.id):
                continue
            try:
                requeued = self._jobs.transition(job.id, JobStatus.QUEUED, error="requeued by reaper: no progress")
            except InvalidTransitionError:
                continue  # finished or cancelled since the query
            self._queue.enqueue(job.id)
            self._bus.publish(
                ProgressEvent(job_id=job.id, status=requeued.status, stage=requeued.stage, progress=requeued.progress)
            )
            self._log.warning("job_reaped", job_id=str(job.id), last_update=job.updated_at.isoformat())
            reaped.append(job.id)
        return reaped
