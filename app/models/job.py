from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, Field

from app.core.errors import InvalidTransitionError


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class Stage(StrEnum):
    EXTRACT = "extract"
    AUDIO = "audio"
    SCOREBOARD = "scoreboard"
    ASR = "asr"
    FUSION = "fusion"
    VLM = "vlm"
    CUT = "cut"


STAGE_ORDER: tuple[Stage, ...] = tuple(Stage)

# RUNNING -> QUEUED is a retry after a transient failure; stage outputs are cached, so it resumes.
_TRANSITIONS: dict[JobStatus, frozenset[JobStatus]] = {
    JobStatus.QUEUED: frozenset({JobStatus.RUNNING, JobStatus.CANCELLED}),
    JobStatus.RUNNING: frozenset({JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.QUEUED, JobStatus.CANCELLED}),
    JobStatus.FAILED: frozenset({JobStatus.QUEUED}),
    JobStatus.SUCCEEDED: frozenset(),
    JobStatus.CANCELLED: frozenset(),
}

TERMINAL = frozenset({JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED})


def can_transition(src: JobStatus, dst: JobStatus) -> bool:
    return dst in _TRANSITIONS[src]


def ensure_transition(src: JobStatus, dst: JobStatus) -> None:
    if not can_transition(src, dst):
        raise InvalidTransitionError(f"cannot move job from {src} to {dst}")


class Job(BaseModel):
    id: UUID
    status: JobStatus
    stage: Stage | None = None
    progress: float = Field(0.0, ge=0.0, le=1.0)
    input_path: str
    input_sha256: str
    original_filename: str
    attempts: int = 0
    error: str | None = None
    highlights_path: str | None = None
    chapters_path: str | None = None
    created_at: datetime
    updated_at: datetime


class ProgressEvent(BaseModel):
    job_id: UUID
    status: JobStatus
    stage: Stage | None
    progress: float
    message: str | None = None
