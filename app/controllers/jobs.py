import asyncio
from collections.abc import AsyncIterator
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, RedirectResponse, Response
from sse_starlette.sse import EventSourceResponse

from app.controllers.deps import get_container, get_job_service
from app.core.container import Container
from app.models.events import Chapter, EventType
from app.models.job import TERMINAL, Job, ProgressEvent
from app.services.jobs import JobService
from app.services.storage import Artifact

router = APIRouter(prefix="/jobs", tags=["jobs"])
# Server-side file paths are internal; clients download artifacts through the endpoints below.
_HIDDEN = {"input_path", "highlights_path", "chapters_path"}
Service = Annotated[JobService, Depends(get_job_service)]


@router.post("", status_code=status.HTTP_202_ACCEPTED, response_model_exclude=_HIDDEN)
def create_job(file: UploadFile, service: Service) -> Job:
    return service.submit_upload(file.file, file.filename or "upload.mp4")


@router.get("", response_model_exclude=_HIDDEN)
def list_jobs(service: Service, limit: int = 50) -> list[Job]:
    return service.recent(limit)


@router.get("/{job_id}", response_model_exclude=_HIDDEN)
def get_job(job_id: UUID, service: Service) -> Job:
    return service.get(job_id)


@router.post("/{job_id}/cancel", response_model_exclude=_HIDDEN)
def cancel_job(job_id: UUID, service: Service) -> Job:
    return service.cancel(job_id)


@router.post("/{job_id}/retry", status_code=status.HTTP_202_ACCEPTED, response_model_exclude=_HIDDEN)
def retry_job(job_id: UUID, service: Service) -> Job:
    return service.retry(job_id)


@router.get("/{job_id}/events")
def list_events(job_id: UUID, service: Service, type: EventType | None = None) -> list[Chapter]:
    return service.events(job_id, type)


def _artifact(found: Artifact | None, media_type: str, name: str) -> Response:
    """Stream a local file (with range support) or redirect to a presigned object-store URL."""
    if found is not None and found.url:
        return RedirectResponse(found.url, status_code=status.HTTP_307_TEMPORARY_REDIRECT)
    if found is None or found.path is None or not found.path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "artifact not ready")
    return FileResponse(found.path, media_type=media_type, filename=name)


@router.get("/{job_id}/chapters", response_model=None)
def download_chapters(job_id: UUID, service: Service) -> Response:
    return _artifact(service.artifact(job_id, "chapters"), "application/json", f"{job_id}-chapters.json")


@router.get("/{job_id}/highlights", response_model=None)
def download_highlights(job_id: UUID, service: Service) -> Response:
    return _artifact(service.artifact(job_id, "highlights"), "video/mp4", f"{job_id}-highlights.mp4")


@router.get("/{job_id}/progress")
async def stream_progress(
    job_id: UUID, request: Request, container: Annotated[Container, Depends(get_container)]
) -> EventSourceResponse:
    """Server-sent events: the current snapshot first, then live updates until the job ends."""
    job = await asyncio.to_thread(container.job_service.get, job_id)

    async def events() -> AsyncIterator[dict[str, str]]:
        snapshot = ProgressEvent(job_id=job.id, status=job.status, stage=job.stage, progress=job.progress)
        yield {"event": "progress", "data": snapshot.model_dump_json()}
        if job.status in TERMINAL:
            return
        async for ev in container.bus.subscribe(job_id):
            if await request.is_disconnected():
                return
            yield {"event": "progress", "data": ev.model_dump_json()}
            if ev.status in TERMINAL:
                return

    return EventSourceResponse(events(), ping=15)
