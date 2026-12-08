"""Use case of the stats service: aggregate a job's items into the stats document.

While a job runs, the latest `items.jsonl` (written after every stage) gives partial
numbers; after it ends the `job_items` rows (or the same file) give the final ones.
"""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import Engine, text
from sqlmodel import Session, col, select

from app.core.config import Settings
from app.core.db import get_engine
from app.core.errors import ApiError
from app.core.events import JobEvent
from app.core.ports import JobRef, jobs_port
from app.services.stats.schemas import StatsOut
from app.shared.stats import compute_stats
from app.shared.types import Item

TERMINAL = ("completed", "failed", "cancelled")


def require_job(settings: Settings, job_id: str) -> JobRef:
    """Return the job reference or raise `404 job_not_found`."""
    ref = jobs_port().get(settings, job_id)
    if ref is None:
        raise ApiError("job_not_found", f"Job '{job_id}' was not found.", 404, {"job_id": job_id})
    return ref


def load_items(ref: JobRef, engine: Engine) -> list[Item]:
    """Read the job's items: `items.jsonl` when present, else the `job_items` rows."""
    path = ref.job_dir / "items.jsonl"
    if path.exists():
        return [
            Item.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
    # Read the table by name: importing the jobs service here would couple the two services.
    with engine.connect() as connection:
        rows = connection.execute(
            text(
                "SELECT item_id, source_id, variant, split, status, reason, width, height, bytes "
                "FROM job_items WHERE job_id = :job_id"
            ),
            {"job_id": ref.id},
        ).all()
    return [
        Item(
            item_id=row.item_id,
            source_id=row.source_id,
            variant=row.variant,
            name=row.item_id,
            path="",
            status=row.status,
            reason=row.reason,
            split=row.split,
            width=row.width,
            height=row.height,
            bytes=row.bytes,
        )
        for row in rows
    ]


def stage_timings(engine: Engine, job_id: str) -> dict[str, float]:
    """Return seconds per finished stage from the job's `stage_finished` events."""
    with Session(engine) as session:
        rows = session.exec(
            select(JobEvent).where(col(JobEvent.job_id) == job_id, col(JobEvent.type) == "stage_finished")
        )
        timings: dict[str, float] = {}
        for row in rows:
            payload = json.loads(row.payload_json)
            timings[str(payload["stage"])] = float(payload.get("seconds", 0.0))
    return timings


def class_names(items: list[Item]) -> list[str]:
    """Class names in YOLO id order, taken from the detections (ids are contiguous per job)."""
    by_id: dict[int, str] = {}
    for item in items:
        for detection in item.detections:
            by_id.setdefault(detection.class_id, detection.class_name)
    return [by_id[key] for key in sorted(by_id)]


def job_stats(settings: Settings, job_id: str) -> StatsOut:
    """`GET /jobs/{id}/stats`."""
    ref = require_job(settings, job_id)
    engine = get_engine(settings)
    items = load_items(ref, engine)
    stats: dict[str, Any] = compute_stats(items, class_names(items), stage_timings(engine, job_id))
    return StatsOut(job_id=job_id, status=ref.status, partial=ref.status not in TERMINAL, **stats)
