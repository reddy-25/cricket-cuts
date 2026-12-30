from contextlib import suppress
from pathlib import Path
from uuid import UUID

from opentelemetry import trace

from app.core.errors import CricketCutsError, InvalidTransitionError, MediaError, ScoreboardNotFoundError
from app.core.logging import get_logger
from app.models.job import Job, JobStatus, ProgressEvent, Stage
from app.pipeline.runner import Pipeline, PipelineResult
from app.repositories.base import EventRepository, JobRepository
from app.services.progress import ProgressBus
from app.services.storage import LocalStorage


class JobCancelledError(CricketCutsError):
    pass


class HighlightService:
    """Runs one job through the pipeline and owns its state transitions on the worker side."""

    def __init__(
        self,
        jobs: JobRepository,
        events: EventRepository,
        runner: Pipeline,
        storage: LocalStorage,
        bus: ProgressBus,
        tracer: trace.Tracer,
    ) -> None:
        self._jobs = jobs
        self._events = events
        self._runner = runner
        self._storage = storage
        self._bus = bus
        self._tracer = tracer
        self._log = get_logger(__name__)

    def _emit(self, job: Job, message: str | None = None) -> None:
        self._bus.publish(
            ProgressEvent(job_id=job.id, status=job.status, stage=job.stage, progress=job.progress, message=message)
        )

    def process(self, job_id: UUID, will_retry: bool = False) -> PipelineResult | None:
        try:
            current = self._jobs.get(job_id)
            if current.status == JobStatus.RUNNING:
                # The queue runs one execution per job id, so RUNNING here means the previous attempt's
                # process died (OOM, timeout kill) without recording it. Reclaim it; cached stages resume.
                self._log.warning("job_reclaimed", job_id=str(job_id))
                current = self._jobs.transition(job_id, JobStatus.QUEUED)
            job = self._jobs.transition(job_id, JobStatus.RUNNING, attempts=current.attempts + 1, error=None)
        except InvalidTransitionError:
            # Already running elsewhere, finished, or cancelled before a worker picked it up.
            self._log.info("job_skipped", job_id=str(job_id))
            return None
        self._emit(job)
        log = self._log.bind(job_id=str(job_id), attempt=job.attempts)

        def on_progress(stage: Stage, progress: float) -> None:
            updated = self._jobs.set_progress(job_id, stage, round(progress, 3))
            if updated.status == JobStatus.CANCELLED:
                raise JobCancelledError(str(job_id))
            self._emit(updated)

        with self._tracer.start_as_current_span("job.process") as span:
            span.set_attribute("job.id", str(job_id))
            span.set_attribute("job.attempt", job.attempts)
            try:
                result = self._runner.run(
                    Path(job.input_path),
                    self._storage.work_dir(job.input_sha256),
                    job.input_sha256,
                    on_progress=on_progress,
                )
            except JobCancelledError:
                log.info("job_cancelled")
                return None
            except (MediaError, ScoreboardNotFoundError) as exc:
                # Bad input, not a transient fault: retrying cannot help, so fail now and do not re-raise.
                span.record_exception(exc)
                log.warning("job_failed_permanently", error=str(exc)[:500])
                with suppress(InvalidTransitionError):
                    self._emit(
                        self._jobs.transition(job_id, JobStatus.FAILED, error=f"{type(exc).__name__}: {exc}"[:2000])
                    )
                return None
            except Exception as exc:
                span.record_exception(exc)
                dst = JobStatus.QUEUED if will_retry else JobStatus.FAILED
                log.exception("job_failed", will_retry=will_retry)
                with suppress(InvalidTransitionError):  # cancelled meanwhile
                    self._emit(self._jobs.transition(job_id, dst, error=f"{type(exc).__name__}: {exc}"[:2000]))
                raise

            highlights = self._storage.publish(result.highlights_path, job_id) if result.highlights_path else None
            chapters = self._storage.publish(result.chapters_path, job_id)
            self._events.replace_for_job(job_id, result.chapters.chapters)
            try:
                done = self._jobs.transition(
                    job_id,
                    JobStatus.SUCCEEDED,
                    progress=1.0,
                    highlights_path=str(highlights) if highlights else None,
                    chapters_path=str(chapters),
                )
            except InvalidTransitionError:
                log.info("job_cancelled_at_finish")
                return None
            self._emit(done)
            log.info(
                "job_succeeded",
                chapters=len(result.chapters.chapters),
                stages=result.stage_seconds,
                cached=result.cached_stages,
            )
            return result
