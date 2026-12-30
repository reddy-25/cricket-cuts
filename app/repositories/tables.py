from sqlalchemy import (
    Column,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB

from app.models.events import EventType
from app.models.job import JobStatus, Stage

metadata = MetaData()


def _enum(cls: type, name: str) -> Enum:
    return Enum(cls, name=name, values_callable=lambda e: [m.value for m in e])


jobs = Table(
    "jobs",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("status", _enum(JobStatus, "job_status"), nullable=False),
    Column("stage", _enum(Stage, "job_stage"), nullable=True),
    Column("progress", Float, nullable=False, server_default="0"),
    Column("input_path", Text, nullable=False),
    Column("input_sha256", String(64), nullable=False),
    Column("original_filename", Text, nullable=False),
    Column("attempts", Integer, nullable=False, server_default="0"),
    Column("error", Text),
    Column("highlights_path", Text),
    Column("chapters_path", Text),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Index("ix_jobs_status", "status"),
    Index("ix_jobs_input_sha256", "input_sha256"),
)

events = Table(
    "events",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("job_id", Uuid, ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False),
    Column("type", _enum(EventType, "event_type"), nullable=False),
    Column("t", Float, nullable=False),
    Column("reel_t", Float),
    Column("confidence", Float, nullable=False),
    Column("signals", JSONB, nullable=False),
    Column("detail", Text),
    Index("ix_events_job_type", "job_id", "type"),
)
