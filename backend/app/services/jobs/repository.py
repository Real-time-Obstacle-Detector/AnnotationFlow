"""Queries of the jobs service, including the atomic claim used by workers.

The queue is a table (D2). Claiming is one `UPDATE ... WHERE id = (SELECT ...)
RETURNING id` statement, so two workers can never take the same job. Writes by a
worker are fenced on `worker_id` so a worker that was declared dead cannot
overwrite the state of a job that was re-queued.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import Engine, delete, func, update
from sqlmodel import Session, col, select

from app.core.events import JobEvent
from app.core.timeutil import utcnow
from app.services.jobs.models import Job, JobItem

TERMINAL = ("completed", "failed", "cancelled")


def insert_job(session: Session, job: Job) -> Job:
    """Insert a new job row."""
    session.add(job)
    session.flush()
    return job


def get_job(session: Session, job_id: str) -> Job | None:
    """Return a job by id."""
    return session.get(Job, job_id)


def list_jobs(session: Session, page: int, page_size: int, status: str | None = None) -> tuple[list[Job], int]:
    """Return one page of jobs (newest first) and the total count."""
    statement = select(Job)
    count = select(func.count()).select_from(Job)
    if status:
        statement = statement.where(col(Job.status) == status)
        count = count.where(col(Job.status) == status)
    total = session.exec(count).one()
    rows = session.exec(
        statement.order_by(col(Job.created_at).desc()).offset((page - 1) * page_size).limit(page_size)
    ).all()
    return list(rows), total


def is_terminal(engine: Engine, job_id: str) -> bool:
    """Return whether the job finished (also true when it no longer exists)."""
    with Session(engine) as session:
        job = session.get(Job, job_id)
        return job is None or job.status in TERMINAL


def claim_next(engine: Engine, worker_id: str, kind: str = "pipeline", now: datetime | None = None) -> str | None:
    """Atomically claim the oldest highest-priority queued job.

    Returns:
        The claimed job id, or `None` when the queue is empty.
    """
    now = now or utcnow()
    next_id = (
        select(Job.id)
        .where(col(Job.status) == "queued", col(Job.kind) == kind)
        .order_by(col(Job.priority).desc(), col(Job.created_at))
        .limit(1)
        .scalar_subquery()
    )
    statement = (
        update(Job)
        .where(col(Job.id) == next_id, col(Job.status) == "queued")
        .values(status="running", worker_id=worker_id, started_at=now, heartbeat_at=now)
        .returning(col(Job.id))
    )
    with engine.begin() as connection:
        return connection.execute(statement).scalar_one_or_none()


def heartbeat(engine: Engine, job_id: str, worker_id: str, now: datetime | None = None) -> bool:
    """Refresh `heartbeat_at`; returns `False` when this worker no longer owns the job."""
    with engine.begin() as connection:
        result = connection.execute(
            update(Job)
            .where(col(Job.id) == job_id, col(Job.worker_id) == worker_id, col(Job.status) == "running")
            .values(heartbeat_at=now or utcnow())
        )
        return result.rowcount == 1


def cancel_requested(engine: Engine, job_id: str) -> bool:
    """Return whether cancellation was requested for the job."""
    with Session(engine) as session:
        job = session.get(Job, job_id)
        return bool(job and job.cancel_requested)


def request_cancel(session: Session, job_id: str) -> None:
    """Set the cancel flag on a job (the worker polls it between items)."""
    session.connection().execute(update(Job).where(col(Job.id) == job_id).values(cancel_requested=True))


def mark_cancelled_if_queued(session: Session, job_id: str) -> bool:
    """Cancel a job that has not started yet; returns whether it was still queued."""
    result = session.connection().execute(
        update(Job)
        .where(col(Job.id) == job_id, col(Job.status) == "queued")
        .values(status="cancelled", cancel_requested=True, finished_at=utcnow())
    )
    return result.rowcount == 1


def finish(engine: Engine, job_id: str, worker_id: str, status: str, summary: dict[str, Any]) -> bool:
    """Set a terminal status if this worker still owns the running job."""
    with engine.begin() as connection:
        result = connection.execute(
            update(Job)
            .where(col(Job.id) == job_id, col(Job.worker_id) == worker_id, col(Job.status) == "running")
            .values(status=status, summary_json=json.dumps(summary, sort_keys=True), finished_at=utcnow())
        )
        return result.rowcount == 1


def requeue_stale(
    engine: Engine,
    stale_after_s: float,
    max_attempts: int,
    now: datetime | None = None,
    everything: bool = False,
) -> tuple[list[str], list[str]]:
    """Re-queue running jobs whose heartbeat is too old.

    A job is re-queued with `attempt + 1` while that stays below `max_attempts`,
    otherwise it fails with `worker_lost`; a job with a pending cancel becomes
    `cancelled`. With `everything=True` every running job counts as stale (used
    when the supervisor starts after a crash).

    Returns:
        `(requeued_ids, failed_ids)`.
    """
    now = now or utcnow()
    cutoff = now - timedelta(seconds=stale_after_s)
    requeued: list[str] = []
    failed: list[str] = []
    with engine.begin() as connection:
        rows = connection.execute(
            select(Job.id, Job.attempt, Job.cancel_requested, Job.heartbeat_at).where(col(Job.status) == "running")
        ).all()
        for job_id, attempt, cancel, beat in rows:
            if not everything and beat is not None and beat >= cutoff:
                continue
            guard = (col(Job.id) == job_id) & (col(Job.status) == "running")
            if cancel:
                connection.execute(update(Job).where(guard).values(status="cancelled", finished_at=now))
            elif attempt + 1 < max_attempts:
                connection.execute(
                    update(Job)
                    .where(guard)
                    .values(status="queued", attempt=attempt + 1, worker_id=None, started_at=None, heartbeat_at=None)
                )
                requeued.append(job_id)
            else:
                summary = json.dumps({"error_code": "worker_lost", "error": "The worker stopped responding."})
                connection.execute(
                    update(Job).where(guard).values(status="failed", summary_json=summary, finished_at=now)
                )
                failed.append(job_id)
    return requeued, failed


def latest_event(engine: Engine, job_id: str, event_type: str) -> dict[str, Any] | None:
    """Return the payload of the newest event of a type, or `None`."""
    with Session(engine) as session:
        row = session.exec(
            select(JobEvent)
            .where(JobEvent.job_id == job_id, JobEvent.type == event_type)
            .order_by(col(JobEvent.seq).desc())
            .limit(1)
        ).first()
    return json.loads(row.payload_json) if row else None


def replace_items(engine: Engine, job_id: str, items: list[JobItem]) -> None:
    """Replace the `job_items` rows of a job (mirror of `items.jsonl`)."""
    with Session(engine) as session:
        session.connection().execute(delete(JobItem).where(col(JobItem.job_id) == job_id))
        session.add_all(items)
        session.commit()


def delete_job(session: Session, job_id: str) -> None:
    """Delete a job with its events and items."""
    connection = session.connection()
    connection.execute(delete(JobEvent).where(col(JobEvent.job_id) == job_id))
    connection.execute(delete(JobItem).where(col(JobItem.job_id) == job_id))
    connection.execute(delete(Job).where(col(Job.id) == job_id))
