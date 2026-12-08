"""Persistence model of model downloads. It never stores a token, only the `needs_token` flag (D18)."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Index
from sqlmodel import Field, SQLModel

from app.core.timeutil import utcnow


class Download(SQLModel, table=True):
    """State of one model download."""

    __tablename__ = "downloads"
    __table_args__ = (Index("ix_downloads_status", "status"),)

    id: str = Field(primary_key=True)
    model_id: str | None = None
    catalog_id: str = ""
    files_done: int = 0
    files_total: int = 0
    requested: str | None = None  # "pause" or "cancel", polled by the worker between chunks
    delete_partial: bool = False
    provider: str = ""
    status: str = "queued"
    bytes_done: int = 0
    bytes_total: int | None = None
    needs_token: bool = False
    error_code: str | None = None
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
