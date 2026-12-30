from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from opentelemetry import trace

from app.core.errors import InvalidTransitionError, MediaError
from app.models.events import ChaptersDoc
from app.models.job import Job, JobStatus, Stage, can_transition
from app.pipeline.runner import PipelineResult, ProgressFn
from app.repositories.memory import InMemoryEventRepository, InMemoryJobRepository
from app.services.highlights import HighlightService
from app.services.progress import InMemoryProgressBus
from app.services.storage import LocalStorage


class FakeRunner:
    def __init__(self, tmp: Path, fail: Exception | None = None, on_stage: Any = None) -> None:
        self.tmp, self.fail, self.on_stage = tmp, fail, on_stage

    def run(
        self, video: Path, work: Path, input_sha: str, on_progress: ProgressFn | None = None, render: bool = True
    ) -> PipelineResult:
        assert on_progress is not None
        on_progress(Stage.EXTRACT, 0.0)
        if self.on_stage:
            self.on_stage()
        on_progress(Stage.SCOREBOARD, 0.5)
        if self.fail:
            raise self.fail
        chapters = self.tmp / "chapters.json"
        doc = ChaptersDoc(source="x.mp4", duration_s=10, reel_duration_s=0, chapters=[])
        chapters.write_text(doc.model_dump_json())
        return PipelineResult(chapters=doc, chapters_path=chapters, highlights_path=None)


@pytest.fixture
def repo() -> InMemoryJobRepository:
    return InMemoryJobRepository()


def _job(repo: InMemoryJobRepository, status: JobStatus = JobStatus.QUEUED) -> Job:
    now = datetime.now(UTC)
    return repo.add(
        Job(
            id=uuid4(),
            status=status,
            input_path="x.mp4",
            input_sha256="ab" * 32,
            original_filename="x.mp4",
            created_at=now,
            updated_at=now,
        )
    )


def _service(
    repo: InMemoryJobRepository, runner: FakeRunner, tmp: Path
) -> tuple[HighlightService, InMemoryProgressBus]:
    bus = InMemoryProgressBus()
    svc = HighlightService(
        repo,
        InMemoryEventRepository(),
        runner,
        LocalStorage(tmp / "data"),
        bus,
        trace.get_tracer("test"),
    )
    return svc, bus


def test_terminal_states_are_final() -> None:
    for dst in JobStatus:
        assert not can_transition(JobStatus.SUCCEEDED, dst)
        assert not can_transition(JobStatus.CANCELLED, dst)
    assert can_transition(JobStatus.FAILED, JobStatus.QUEUED)  # manual retry
    assert not can_transition(JobStatus.QUEUED, JobStatus.SUCCEEDED)


def test_success_path_records_attempt_progress_and_artifacts(repo: InMemoryJobRepository, tmp_path: Path) -> None:
    job = _job(repo)
    svc, bus = _service(repo, FakeRunner(tmp_path), tmp_path)
    svc.process(job.id)
    done = repo.get(job.id)
    assert (done.status, done.attempts, done.progress) == (JobStatus.SUCCEEDED, 1, 1.0)
    assert done.chapters_path and Path(done.chapters_path).exists()
    assert bus.published[0].status == JobStatus.RUNNING
    assert bus.published[-1].status == JobStatus.SUCCEEDED


def test_failure_requeues_while_retries_remain_then_fails(repo: InMemoryJobRepository, tmp_path: Path) -> None:
    job = _job(repo)
    svc, _ = _service(repo, FakeRunner(tmp_path, fail=RuntimeError("ffmpeg died")), tmp_path)
    with pytest.raises(RuntimeError):
        svc.process(job.id, will_retry=True)
    assert repo.get(job.id).status == JobStatus.QUEUED
    with pytest.raises(RuntimeError):
        svc.process(job.id, will_retry=False)
    failed = repo.get(job.id)
    assert (failed.status, failed.attempts) == (JobStatus.FAILED, 2)
    assert failed.error and "ffmpeg died" in failed.error


def test_bad_input_fails_without_retry(repo: InMemoryJobRepository, tmp_path: Path) -> None:
    job = _job(repo)
    svc, _ = _service(repo, FakeRunner(tmp_path, fail=MediaError("no video stream")), tmp_path)
    assert svc.process(job.id, will_retry=True) is None  # returns instead of raising, so the queue won't retry
    assert repo.get(job.id).status == JobStatus.FAILED


def test_cancel_during_run_stops_at_next_stage(repo: InMemoryJobRepository, tmp_path: Path) -> None:
    job = _job(repo)
    runner = FakeRunner(tmp_path, on_stage=lambda: repo.transition(job.id, JobStatus.CANCELLED))
    svc, _ = _service(repo, runner, tmp_path)
    assert svc.process(job.id) is None
    assert repo.get(job.id).status == JobStatus.CANCELLED


def test_finished_or_cancelled_jobs_are_not_rerun(repo: InMemoryJobRepository, tmp_path: Path) -> None:
    svc, _ = _service(repo, FakeRunner(tmp_path), tmp_path)
    for status in (JobStatus.SUCCEEDED, JobStatus.CANCELLED):
        job = _job(repo, status)
        assert svc.process(job.id) is None
        assert repo.get(job.id).attempts == 0


def test_running_job_left_by_a_dead_worker_is_reclaimed(repo: InMemoryJobRepository, tmp_path: Path) -> None:
    job = _job(repo, JobStatus.RUNNING)
    svc, _ = _service(repo, FakeRunner(tmp_path), tmp_path)
    svc.process(job.id)
    assert repo.get(job.id).status == JobStatus.SUCCEEDED


def test_invalid_transition_raises(repo: InMemoryJobRepository) -> None:
    job = _job(repo, JobStatus.SUCCEEDED)
    with pytest.raises(InvalidTransitionError):
        repo.transition(job.id, JobStatus.RUNNING)
