"""Job events: the `job_events` table and the emitter that workers use to write it.

Every job has its own monotonically increasing `seq`. The API streams the rows
over SSE and a reconnecting client resumes after its `Last-Event-ID`. See docs:
01-system-design/03-job-runner section 5.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from sqlalchemy import Engine, text
from sqlmodel import Field, SQLModel

from app.core.timeutil import db_timestamp, utcnow


class JobEvent(SQLModel, table=True):
    """One progress, status or log event of a job."""

    __tablename__ = "job_events"

    job_id: str = Field(primary_key=True, index=True)
    seq: int = Field(primary_key=True)
    type: str
    payload_json: str = "{}"
    created_at: datetime = Field(default_factory=utcnow)


_INSERT_EVENT = text(
    "INSERT INTO job_events (job_id, seq, type, payload_json, created_at) "
    "SELECT :job_id, COALESCE(MAX(seq), 0) + 1, :type, :payload, :created_at "
    "FROM job_events WHERE job_id = :job_id"
)


def insert_event(engine: Engine, job_id: str, event_type: str, payload: Any) -> None:
    """Append one event with the next per-job sequence number (atomic single statement)."""
    with engine.begin() as connection:
        connection.execute(
            _INSERT_EVENT,
            {
                "job_id": job_id,
                "type": event_type,
                "payload": json.dumps(payload, sort_keys=True, default=str),
                "created_at": db_timestamp(),
            },
        )
