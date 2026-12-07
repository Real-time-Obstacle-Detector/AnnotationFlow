"""Queries of the imports service."""

from __future__ import annotations

from sqlmodel import Session

from app.services.imports.models import ImportRecord


def insert_import(session: Session, record: ImportRecord) -> ImportRecord:
    """Insert an import row."""
    session.add(record)
    session.flush()
    return record


def get_import(session: Session, import_id: str) -> ImportRecord | None:
    """Return an import by id."""
    return session.get(ImportRecord, import_id)
