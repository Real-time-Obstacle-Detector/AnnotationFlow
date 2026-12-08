"""API contract of the model cache endpoints."""

from __future__ import annotations

from pydantic import BaseModel


class CacheModel(BaseModel):
    """Disk use of one downloaded model."""

    model_id: str
    catalog_id: str
    name: str
    size_bytes: int
    last_used_at: str | None = None


class CachePartial(BaseModel):
    """Unfinished files of one model."""

    catalog_id: str
    bytes: int
    age_days: float


class CacheOut(BaseModel):
    """Response of `GET /models/cache`."""

    dir: str
    total_bytes: int
    free_bytes: int
    models: list[CacheModel]
    partials: list[CachePartial]


class CleanOut(BaseModel):
    """Response of `POST /models/cache/clean-partials`."""

    freed_bytes: int
