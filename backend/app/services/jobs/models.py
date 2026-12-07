"""Persistence models of the jobs service: `jobs` and `job_items`. See docs: 01-system-design/04-data-model."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Index
from sqlmodel import Field, SQLModel

from app.core.timeutil import utcnow


class Job(SQLModel, table=True):
    """A queued, running or finished pipeline job. `definition_json` never contains secrets."""

    __tablename__ = "jobs"
    __table_args__ = (Index("ix_jobs_queue", "status", "kind", "priority", "created_at"),)

    id: str = Field(primary_key=True)
    kind: str = "pipeline"
    status: str = "queued"
    definition_json: str = "{}"
    plan_json: str | None = None
    summary_json: str | None = None
    worker_id: str | None = None
    attempt: int = 0
    priority: int = 0
    cancel_requested: bool = False
    retry_of: str | None = None
    created_at: datetime = Field(default_factory=utcnow)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    heartbeat_at: datetime | None = None
    job_dir: str | None = None


class JobItem(SQLModel, table=True):
    """One image of a job (mirror of `items.jsonl`) used by the statistics queries."""

    __tablename__ = "job_items"
    __table_args__ = (Index("ix_job_items_stats", "job_id", "split", "status"),)

    job_id: str = Field(primary_key=True)
    item_id: str = Field(primary_key=True)
    source_id: str
    variant: str = "original"
    split: str | None = None
    status: str = "ok"
    reason: str | None = None
    width: int | None = None
    height: int | None = None
    bytes: int | None = None
    n_detections: int = 0
