from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from app.models.job import Job, JobStatus
from app.repositories.memory import InMemoryJobRepository
from app.services.progress import InMemoryProgressBus
from app.services.reaper import StaleJobReaper


class FakeQueue:
    def __init__(self, active: set[UUID]) -> None:
        self.active, self.enqueued = active, list[UUID]()

    def enqueue(self, job_id: UUID) -> None:
        self.enqueued.append(job_id)

    def is_active(self, job_id: UUID) -> bool:
        return job_id in self.active


def _job(repo: InMemoryJobRepository, status: JobStatus, age: timedelta) -> Job:
    t = datetime.now(UTC) - age
    return repo.add(
        Job(
            id=uuid4(),
            status=status,
            input_path="x",
            input_sha256="a" * 64,
            original_filename="x",
            created_at=t,
            updated_at=t,
        )
    )


def test_reaps_only_stale_running_jobs_the_queue_lost() -> None:
    repo = InMemoryJobRepository()
    lost = _job(repo, JobStatus.RUNNING, timedelta(hours=1))
    held = _job(repo, JobStatus.RUNNING, timedelta(hours=1))  # a live worker still owns it
    fresh = _job(repo, JobStatus.RUNNING, timedelta(seconds=30))
    _job(repo, JobStatus.FAILED, timedelta(hours=1))
    queue = FakeQueue(active={held.id})
    reaped = StaleJobReaper(repo, queue, InMemoryProgressBus(), timedelta(minutes=30)).reap()
    assert reaped == [lost.id] and queue.enqueued == [lost.id]
    assert repo.get(lost.id).status == JobStatus.QUEUED
    assert repo.get(fresh.id).status == repo.get(held.id).status == JobStatus.RUNNING
