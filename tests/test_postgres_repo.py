"""Runs against a real Postgres (CI service or the compose stack) after applying the Alembic migration."""

import os
from collections.abc import Iterator
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine

from app.core.errors import InvalidTransitionError
from app.models.events import Chapter, EventType
from app.models.job import Job, JobStatus, Stage
from app.repositories.postgres import PostgresEventRepository, PostgresJobRepository

URL = os.environ.get("CC_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="CC_TEST_DATABASE_URL not set")


@pytest.fixture(scope="module")
def engine() -> Iterator[Engine]:
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", URL or "")
    command.upgrade(cfg, "head")
    eng = create_engine(URL or "")
    yield eng
    eng.dispose()


def test_transitions_are_enforced_in_sql_and_events_round_trip(engine: Engine) -> None:
    jobs, events = PostgresJobRepository(engine), PostgresEventRepository(engine)
    now = datetime.now(UTC)
    job = jobs.add(
        Job(
            id=uuid4(),
            status=JobStatus.QUEUED,
            input_path="x.mp4",
            input_sha256="ab" * 32,
            original_filename="x.mp4",
            created_at=now,
            updated_at=now,
        )
    )
    running = jobs.transition(job.id, JobStatus.RUNNING, attempts=1)
    assert (running.status, running.attempts) == (JobStatus.RUNNING, 1)
    with pytest.raises(InvalidTransitionError):
        jobs.transition(job.id, JobStatus.RUNNING)  # a second worker cannot claim it
    assert jobs.set_progress(job.id, Stage.SCOREBOARD, 0.4).stage == Stage.SCOREBOARD
    jobs.transition(job.id, JobStatus.SUCCEEDED, progress=1.0)

    chapters = [
        Chapter(type=EventType.WICKET, t=70.8, reel_t=6.8, confidence=0.8, signals={"audio": 0.7}),
        Chapter(type=EventType.FOUR, t=40.7, reel_t=1.0, confidence=0.79, signals={"audio": 0.77}),
    ]
    events.replace_for_job(job.id, chapters)
    events.replace_for_job(job.id, chapters)  # idempotent on retry
    assert [c.t for c in events.list_for_job(job.id)] == [40.7, 70.8]
    assert [c.type for c in events.list_for_job(job.id, EventType.WICKET)] == [EventType.WICKET]
