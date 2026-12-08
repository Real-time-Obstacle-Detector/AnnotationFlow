"""Persistence models for installed or known detector models: `models` and `model_files`."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Index
from sqlmodel import Field, SQLModel

from app.core.timeutil import utcnow


class ModelRecord(SQLModel, table=True):
    """One row per installed or known model (catalog entry or custom model)."""

    __tablename__ = "models"
    __table_args__ = (Index("ix_models_origin_state", "origin", "state"),)

    id: str = Field(primary_key=True)
    origin: str = "catalog"
    catalog_id: str | None = None
    name: str = ""
    family: str | None = None
    runtime: str | None = None
    format: str | None = None
    license: str | None = None
    task: str | None = None
    classes_json: str | None = None
    input_size: int | None = None
    spec_yaml: str | None = None
    path: str | None = None
    link_mode: str | None = None
    state: str = "not_downloaded"
    size_bytes: int | None = None
    added_at: datetime = Field(default_factory=utcnow)
    last_used_at: datetime | None = None
    revision: str | None = None
    license_accepted_at: datetime | None = None


class ModelFile(SQLModel, table=True):
    """Integrity record of one file of a model (D17)."""

    __tablename__ = "model_files"

    model_id: str = Field(primary_key=True)
    rel_path: str = Field(primary_key=True)
    sha256: str | None = None
    size_bytes: int | None = None
    verified_at: datetime | None = None
