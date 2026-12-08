"""API contract of the stats route (see docs: 12-logs-and-statistics/API)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class SplitOut(BaseModel):
    """The slices of the pie: images per split and the images that could not be annotated."""

    train: int = 0
    valid: int = 0
    test: int = 0
    not_annotated: int = 0
    pending: int = Field(default=0, description="Images not yet assigned to a split (a job that is still running).")


class CardsOut(BaseModel):
    """The three cards below the pie."""

    duplicated: int = 0
    failed: int = 0
    skipped: int = 0
    skipped_reasons: dict[str, int] = Field(default_factory=dict)
    failed_reasons: dict[str, int] = Field(default_factory=dict)


class ClassOut(BaseModel):
    """Boxes of one class per split and the number of images that contain it."""

    name: str
    boxes: dict[str, int]
    images: int


class TotalsOut(BaseModel):
    """Overall counts."""

    items: int = 0
    ok: int = 0
    boxes: int = 0


class StatsOut(BaseModel):
    """Response of `GET /jobs/{id}/stats`; available while the job runs (`partial`) and after."""

    job_id: str
    status: str
    partial: bool
    split: SplitOut
    cards: CardsOut
    classes: list[ClassOut] = Field(default_factory=list)
    sources: dict[str, int] = Field(default_factory=dict)
    privacy: dict[str, Any] | None = None
    compression: dict[str, Any] | None = None
    timings_s: dict[str, float] = Field(default_factory=dict)
    totals: TotalsOut = Field(default_factory=TotalsOut)
