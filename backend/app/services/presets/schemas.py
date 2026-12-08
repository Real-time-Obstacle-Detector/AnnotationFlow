"""API contract of the presets service (see docs: 10-backend/JOBS-API, section Presets)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.pipeline.definition import StageSpec


class PresetDefinition(BaseModel):
    """A job definition without source, secrets or import ids."""

    version: int = 1
    name: str | None = None
    stages: list[StageSpec] = Field(default_factory=list)


class PresetIn(BaseModel):
    """Body of `POST /presets` and `PUT /presets/{id}`."""

    name: str = Field(min_length=1, max_length=120)
    description: str = ""
    definition: PresetDefinition


class PresetSummary(BaseModel):
    """List item."""

    id: str
    name: str
    description: str
    updated_at: str


class PresetOut(PresetSummary):
    """Full preset."""

    definition: dict[str, Any]
    created_at: str


class PresetList(BaseModel):
    """Response of `GET /presets`."""

    items: list[PresetSummary]


class PresetCreated(BaseModel):
    """Response of the create and import routes."""

    id: str
