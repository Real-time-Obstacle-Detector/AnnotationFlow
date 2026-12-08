"""Queries of the `downloads` table: atomic claim, control flags and progress."""

from __future__ import annotations

from typing import Any

from sqlalchemy import Engine, update
from sqlmodel import Session, col, select

from app.core.timeutil import utcnow
from app.services.models.downloads.models import Download

ACTIVE = ("queued", "running", "paused", "failed")


def get(engine: Engine, download_id: str) -> Download | None:
    """One download."""
    with Session(engine, expire_on_commit=False) as session:
        return session.get(Download, download_id)


def latest_for(engine: Engine, catalog_id: str) -> Download | None:
    """The unfinished download of a catalog model, if any."""
    with Session(engine, expire_on_commit=False) as session:
        statement = (
            select(Download)
            .where(Download.catalog_id == catalog_id, col(Download.status).in_(ACTIVE))
            .order_by(col(Download.created_at).desc())
        )
        return session.exec(statement).first()


def list_all(engine: Engine, limit: int = 50) -> list[Download]:
    """Recent downloads, newest first."""
    with Session(engine, expire_on_commit=False) as session:
        return list(session.exec(select(Download).order_by(col(Download.created_at).desc()).limit(limit)))


def save(engine: Engine, download: Download) -> Download:
    """Insert or replace a row."""
    with Session(engine, expire_on_commit=False) as session:
        merged = session.merge(download)
        session.commit()
        return merged


def patch(engine: Engine, download_id: str, **fields: Any) -> None:
    """Update some columns of a row."""
    with engine.begin() as connection:
        connection.execute(
            update(Download).where(col(Download.id) == download_id).values(updated_at=utcnow(), **fields)
        )


def claim_next(engine: Engine) -> str | None:
    """Atomically move the oldest queued download to `running`."""
    next_id = (
        select(Download.id)
        .where(col(Download.status) == "queued")
        .order_by(col(Download.created_at))
        .limit(1)
        .scalar_subquery()
    )
    statement = (
        update(Download)
        .where(col(Download.id) == next_id, col(Download.status) == "queued")
        .values(status="running", updated_at=utcnow())
        .returning(col(Download.id))
    )
    with engine.begin() as connection:
        return connection.execute(statement).scalar_one_or_none()


def pause_orphans(engine: Engine) -> list[str]:
    """Downloads a stopped worker left `running` become `paused`; a token download must ask again (D18)."""
    with Session(engine) as session:
        rows = list(session.exec(select(Download).where(Download.status == "running")))
        for row in rows:
            row.status = "paused"
            row.requested = None
            row.error_code = "token_required" if row.needs_token else None
            session.add(row)
        session.commit()
        return [row.id for row in rows]
