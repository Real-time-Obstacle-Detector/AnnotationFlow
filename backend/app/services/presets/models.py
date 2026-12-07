"""Persistence model of the presets service (D8): named, reusable job definitions."""

from __future__ import annotations

from datetime import datetime

from sqlmodel import Field, SQLModel

from app.core.timeutil import utcnow


class Preset(SQLModel, table=True):
    """A saved job definition without source, secrets or import ids."""

    __tablename__ = "presets"

    id: str = Field(primary_key=True)
    name: str = Field(unique=True, index=True)
    description: str = ""
    definition_json: str = "{}"
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
