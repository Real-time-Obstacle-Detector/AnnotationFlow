"""API contract of the logs routes (see docs: 12-logs-and-statistics/API and LOG-FORMAT)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class LogRecord(BaseModel):
    """One JSONL log record."""

    ts: str
    seq: int
    job_id: str
    level: str
    tag: str
    stage: str | None = None
    image: str | None = None
    item_id: str | None = None
    message: str
    data: dict[str, Any] | None = None


class TagCount(BaseModel):
    """A tag with how often it occurred (for the search chips)."""

    tag: str
    count: int
    warnings: int = 0
    errors: int = 0


class TagsOut(BaseModel):
    """Response of `GET /jobs/{id}/logs/tags`."""

    tags: list[TagCount] = Field(default_factory=list)


class LogFile(BaseModel):
    """One downloadable log file."""

    name: str
    bytes: int
    url: str


class LogFilesOut(BaseModel):
    """Response of `GET /jobs/{id}/logs/files`."""

    files: list[LogFile] = Field(default_factory=list)
