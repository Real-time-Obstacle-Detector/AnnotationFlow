"""Queries of the imports service, including the atomic claim used by the import worker."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Engine, func, text, update
from sqlmodel import Session, col, select

from app.core.timeutil import utcnow
from app.services.imports.models import ImportRecord

TERMINAL = ("ready", "failed")


def insert_import(session: Session, record: ImportRecord) -> ImportRecord:
    """Insert an import row."""
    session.add(record)
    session.flush()
    return record


def get_import(session: Session, import_id: str) -> ImportRecord | None:
    """Return an import by id."""
    return session.get(ImportRecord, import_id)


def list_imports(session: Session, page: int, page_size: int) -> tuple[list[ImportRecord], int]:
    """Return one page of imports (newest first) and the total count."""
    total = session.exec(select(func.count()).select_from(ImportRecord)).one()
    rows = session.exec(
        select(ImportRecord)
        .order_by(col(ImportRecord.created_at).desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    return list(rows), total


def is_terminal(engine: Engine, import_id: str) -> bool:
    """Return whether the import finished (also true when it no longer exists)."""
    with Session(engine) as session:
        record = session.get(ImportRecord, import_id)
        return record is None or record.status in TERMINAL


def claim_next(engine: Engine) -> str | None:
    """Atomically move the oldest queued import to `running` and return its id."""
    next_id = (
        select(ImportRecord.id)
        .where(col(ImportRecord.status) == "queued")
        .order_by(col(ImportRecord.created_at))
        .limit(1)
        .scalar_subquery()
    )
    statement = (
        update(ImportRecord)
        .where(col(ImportRecord.id) == next_id, col(ImportRecord.status) == "queued")
        .values(status="running")
        .returning(col(ImportRecord.id))
    )
    with engine.begin() as connection:
        return connection.execute(statement).scalar_one_or_none()


def requeue_running(engine: Engine) -> list[str]:
    """Put imports a crashed worker left in `running` back in the queue; returns their ids."""
    with engine.begin() as connection:
        ids = [
            row[0] for row in connection.execute(select(ImportRecord.id).where(col(ImportRecord.status) == "running"))
        ]
        if ids:
            connection.execute(update(ImportRecord).where(col(ImportRecord.id).in_(ids)).values(status="queued"))
    return ids


def finish(
    engine: Engine,
    import_id: str,
    status: str,
    file_count: int,
    total_bytes: int,
    report_json: str | None,
    error_code: str | None = None,
    error_message: str | None = None,
    now: datetime | None = None,
) -> None:
    """Write the terminal state of an import."""
    with engine.begin() as connection:
        connection.execute(
            update(ImportRecord)
            .where(col(ImportRecord.id) == import_id)
            .values(
                status=status,
                file_count=file_count,
                bytes=total_bytes,
                report_json=report_json,
                error_code=error_code,
                error_message=error_message,
                finished_at=now or utcnow(),
            )
        )


def update_counts(session: Session, import_id: str, file_count: int, total_bytes: int, report_json: str) -> None:
    """Refresh the counters and report of an import (after appending uploads)."""
    session.connection().execute(
        update(ImportRecord)
        .where(col(ImportRecord.id) == import_id)
        .values(file_count=file_count, bytes=total_bytes, report_json=report_json)
    )


def active_jobs_using(session: Session, import_id: str) -> int:
    """Count queued or running jobs whose definition names this import.

    Reads the `jobs` table by name instead of importing the jobs service, so the
    two services stay independent.
    """
    pattern = f'%"import_id": "{import_id}"%'
    row = session.connection().execute(
        text("SELECT COUNT(*) FROM jobs WHERE status IN ('queued', 'running') AND definition_json LIKE :pattern"),
        {"pattern": pattern},
    )
    return int(row.scalar_one())


def delete_import(session: Session, import_id: str) -> None:
    """Delete the import row."""
    record = session.get(ImportRecord, import_id)
    if record is not None:
        session.delete(record)
        session.flush()
