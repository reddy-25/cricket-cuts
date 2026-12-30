"""RQ entry point. RQ forks a work-horse per job, so the container (and its models) live for one job only;
that keeps memory from creeping across long matches at the cost of reloading the OCR model (~1 s)."""

from uuid import UUID

from app.core.config import Settings
from app.core.container import build_container
from app.core.logging import configure_logging


def process_job(job_id: str) -> dict[str, object] | None:
    from rq import get_current_job

    settings = Settings()
    configure_logging(settings.log_level, settings.log_json)
    container = build_container(settings)
    rq_job = get_current_job()
    will_retry = bool(rq_job and rq_job.retries_left)
    result = container.highlight_service().process(UUID(job_id), will_retry=will_retry)
    if result is None:
        return None
    return {"chapters": len(result.chapters.chapters), "stage_seconds": result.stage_seconds}
