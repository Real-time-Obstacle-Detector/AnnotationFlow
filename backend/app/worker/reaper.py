"""Reaper: re-queues jobs whose worker stopped sending heartbeats (docs: 01-system-design/03-job-runner section 3)."""

from __future__ import annotations

from sqlalchemy import Engine

from app.core.config import Settings
from app.core.events import insert_event
from app.services.jobs import repository


def reap(engine: Engine, settings: Settings, everything: bool = False) -> tuple[list[str], list[str]]:
    """Re-queue or fail running jobs with a stale heartbeat and announce it on their event streams.

    Args:
        engine: Database engine.
        settings: Provides `stale_after_s` and `max_attempts`.
        everything: Treat every running job as stale (supervisor start after a crash).

    Returns:
        `(requeued_ids, failed_ids)`.
    """
    requeued, failed = repository.requeue_stale(
        engine, settings.stale_after_s, settings.max_attempts, everything=everything
    )
    for job_id in requeued:
        insert_event(engine, job_id, "job_status", {"status": "queued", "reason": "worker_lost"})
    for job_id in failed:
        insert_event(engine, job_id, "job_status", {"status": "failed", "error_code": "worker_lost"})
    return requeued, failed
