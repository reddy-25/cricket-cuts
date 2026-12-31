from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import Engine, delete, func, insert, select, update
from sqlalchemy.engine import RowMapping

from app.core.errors import InvalidTransitionError, NotFoundError
from app.models.events import Chapter, EventType
from app.models.job import Job, JobStatus, Stage, can_transition
from app.repositories.tables import events, jobs


def _job(row: RowMapping) -> Job:
    return Job.model_validate(dict(row))


class PostgresJobRepository:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def add(self, job: Job) -> Job:
        with self._engine.begin() as conn:
            row = conn.execute(insert(jobs).values(**job.model_dump()).returning(*jobs.c)).mappings().one()
        return _job(row)

    def get(self, job_id: UUID) -> Job:
        with self._engine.connect() as conn:
            row = conn.execute(select(jobs).where(jobs.c.id == job_id)).mappings().one_or_none()
        if row is None:
            raise NotFoundError(f"job {job_id} not found")
        return _job(row)

    def recent(self, limit: int = 50) -> list[Job]:
        with self._engine.connect() as conn:
            rows = conn.execute(select(jobs).order_by(jobs.c.created_at.desc()).limit(limit)).mappings().all()
        return [_job(r) for r in rows]

    def transition(self, job_id: UUID, dst: JobStatus, **fields: Any) -> Job:
        allowed_from = [s for s in JobStatus if can_transition(s, dst)]
        # The WHERE on status makes the state machine check and the write one atomic statement.
        stmt = (
            update(jobs)
            .where(jobs.c.id == job_id, jobs.c.status.in_(allowed_from))
            .values(status=dst, updated_at=func.now(), **fields)
            .returning(*jobs.c)
        )
        with self._engine.begin() as conn:
            row = conn.execute(stmt).mappings().one_or_none()
        if row is None:
            current = self.get(job_id)
            raise InvalidTransitionError(f"cannot move job from {current.status} to {dst}")
        return _job(row)

    def set_progress(self, job_id: UUID, stage: Stage, progress: float) -> Job:
        stmt = (
            update(jobs)
            .where(jobs.c.id == job_id)
            .values(stage=stage, progress=progress, updated_at=func.now())
            .returning(*jobs.c)
        )
        with self._engine.begin() as conn:
            row = conn.execute(stmt).mappings().one_or_none()
        if row is None:
            raise NotFoundError(f"job {job_id} not found")
        return _job(row)

    def stale_running(self, older_than: datetime) -> list[Job]:
        stmt = select(jobs).where(jobs.c.status == JobStatus.RUNNING, jobs.c.updated_at < older_than)
        with self._engine.connect() as conn:
            return [_job(r) for r in conn.execute(stmt).mappings().all()]


class PostgresEventRepository:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def replace_for_job(self, job_id: UUID, chapters: list[Chapter]) -> None:
        with self._engine.begin() as conn:
            conn.execute(delete(events).where(events.c.job_id == job_id))
            if chapters:
                conn.execute(insert(events), [{"job_id": job_id, **c.model_dump(mode="json")} for c in chapters])

    def list_for_job(self, job_id: UUID, event_type: EventType | None = None) -> list[Chapter]:
        stmt = select(events).where(events.c.job_id == job_id).order_by(events.c.t)
        if event_type is not None:
            stmt = stmt.where(events.c.type == event_type)
        with self._engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
        return [Chapter.model_validate({k: v for k, v in r.items() if k not in ("id", "job_id")}) for r in rows]
