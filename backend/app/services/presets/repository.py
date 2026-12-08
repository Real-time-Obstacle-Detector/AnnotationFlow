"""Queries of the presets service."""

from __future__ import annotations

from sqlalchemy import func
from sqlmodel import Session, col, select

from app.services.presets.models import Preset


def insert(session: Session, preset: Preset) -> Preset:
    """Insert a preset."""
    session.add(preset)
    session.flush()
    return preset


def get(session: Session, preset_id: str) -> Preset | None:
    """Return a preset by id."""
    return session.get(Preset, preset_id)


def get_by_name(session: Session, name: str) -> Preset | None:
    """Return a preset by its unique name."""
    return session.exec(select(Preset).where(Preset.name == name)).first()


def list_all(session: Session, page: int, page_size: int) -> tuple[list[Preset], int]:
    """Return one page of presets ordered by name, and the total."""
    total = session.exec(select(func.count()).select_from(Preset)).one()
    rows = session.exec(select(Preset).order_by(col(Preset.name)).offset((page - 1) * page_size).limit(page_size)).all()
    return list(rows), total


def delete(session: Session, preset: Preset) -> None:
    """Delete a preset."""
    session.delete(preset)
    session.flush()
