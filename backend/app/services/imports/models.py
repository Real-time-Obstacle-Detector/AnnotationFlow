"""Persistence model of the imports service: one row per imported image set."""

from __future__ import annotations

from datetime import datetime

from sqlmodel import Field, SQLModel

from app.core.timeutil import utcnow


class ImportRecord(SQLModel, table=True):
    """An imported set of images stored under `<home>/imports/<id>`. `source_label` never holds tokens."""

    __tablename__ = "imports"

    id: str = Field(primary_key=True)
    kind: str = "upload"
    source_label: str = ""
    status: str = "ready"
    file_count: int = 0
    bytes: int = 0
    created_at: datetime = Field(default_factory=utcnow)
    dir: str = ""
