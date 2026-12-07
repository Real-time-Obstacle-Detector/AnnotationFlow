"""Persistence model of the imports service: one row per imported image set."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Index
from sqlmodel import Field, SQLModel

from app.core.timeutil import utcnow


class ImportRecord(SQLModel, table=True):
    """An imported set of images stored under `<home>/imports/<id>`.

    `status` is `queued`, `running`, `ready` or `failed`. `task_json` holds the
    parameters of a queued background import (folder, archive, Drive, video);
    `source_label` never holds tokens.
    """

    __tablename__ = "imports"
    __table_args__ = (Index("ix_imports_status", "status", "created_at"),)

    id: str = Field(primary_key=True)
    kind: str = "upload"
    source_label: str = ""
    status: str = "ready"
    file_count: int = 0
    bytes: int = 0
    created_at: datetime = Field(default_factory=utcnow)
    dir: str = ""
    name: str = ""
    report_json: str | None = None
    task_json: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    finished_at: datetime | None = None
