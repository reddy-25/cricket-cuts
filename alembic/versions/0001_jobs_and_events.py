"""jobs and events

Revision ID: 0001
Revises:
Create Date: 2026-12-30
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

JOB_STATUS = ("queued", "running", "succeeded", "failed", "cancelled")
STAGES = ("extract", "audio", "scoreboard", "asr", "fusion", "vlm", "cut")
EVENT_TYPES = ("four", "six", "wicket", "milestone", "excitement")


def upgrade() -> None:
    op.create_table(
        "jobs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("status", sa.Enum(*JOB_STATUS, name="job_status"), nullable=False),
        sa.Column("stage", sa.Enum(*STAGES, name="job_stage"), nullable=True),
        sa.Column("progress", sa.Float(), nullable=False, server_default="0"),
        sa.Column("input_path", sa.Text(), nullable=False),
        sa.Column("input_sha256", sa.String(64), nullable=False),
        sa.Column("original_filename", sa.Text(), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("error", sa.Text()),
        sa.Column("highlights_path", sa.Text()),
        sa.Column("chapters_path", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_jobs_status", "jobs", ["status"])
    op.create_index("ix_jobs_input_sha256", "jobs", ["input_sha256"])
    op.create_table(
        "events",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("job_id", sa.Uuid(), sa.ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False),
        sa.Column("type", sa.Enum(*EVENT_TYPES, name="event_type"), nullable=False),
        sa.Column("t", sa.Float(), nullable=False),
        sa.Column("reel_t", sa.Float()),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("signals", postgresql.JSONB(), nullable=False),
        sa.Column("detail", sa.Text()),
    )
    op.create_index("ix_events_job_type", "events", ["job_id", "type"])


def downgrade() -> None:
    op.drop_table("events")
    op.drop_table("jobs")
    for name in ("event_type", "job_stage", "job_status"):
        sa.Enum(name=name).drop(op.get_bind(), checkfirst=True)
