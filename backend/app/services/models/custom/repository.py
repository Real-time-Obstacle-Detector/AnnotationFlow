"""Queries of the custom-model service: `models` and `model_files` rows with `origin = custom`."""

from __future__ import annotations

from sqlalchemy import delete, func
from sqlmodel import Session, col, select

from app.services.models.catalog.models import ModelFile, ModelRecord


def insert(session: Session, record: ModelRecord, files: list[ModelFile]) -> ModelRecord:
    """Insert a model with its file rows."""
    session.add(record)
    session.add_all(files)
    session.flush()
    return record


def get(session: Session, model_id: str) -> ModelRecord | None:
    """Return a model row by id."""
    return session.get(ModelRecord, model_id)


def get_by_name(session: Session, name: str) -> ModelRecord | None:
    """Return a custom model by its (unique among custom models) name."""
    return session.exec(select(ModelRecord).where(ModelRecord.origin == "custom", ModelRecord.name == name)).first()


def list_models(session: Session, origin: str | None) -> list[ModelRecord]:
    """Return models (newest first), optionally only one origin."""
    statement = select(ModelRecord)
    if origin:
        statement = statement.where(ModelRecord.origin == origin)
    return list(session.exec(statement.order_by(col(ModelRecord.added_at).desc())))


def count_custom(session: Session) -> int:
    """Number of custom models."""
    return session.exec(select(func.count()).select_from(ModelRecord).where(ModelRecord.origin == "custom")).one()


def files_of(session: Session, model_id: str) -> list[ModelFile]:
    """File rows of a model."""
    return list(session.exec(select(ModelFile).where(ModelFile.model_id == model_id)))


def replace_files(session: Session, model_id: str, files: list[ModelFile]) -> None:
    """Replace the file rows of a model."""
    session.connection().execute(delete(ModelFile).where(col(ModelFile.model_id) == model_id))
    session.add_all(files)
    session.flush()


def delete_model(session: Session, model_id: str) -> None:
    """Delete a model and its file rows."""
    session.connection().execute(delete(ModelFile).where(col(ModelFile.model_id) == model_id))
    session.connection().execute(delete(ModelRecord).where(col(ModelRecord.id) == model_id))
    session.flush()
