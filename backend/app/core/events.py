"""Job events: the `job_events` table and the emitter that workers use to write it.

Every job has its own monotonically increasing `seq`. The API streams the rows
over SSE and a reconnecting client resumes after its `Last-Event-ID`. See docs:
01-system-design/03-job-runner section 5.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

from sqlalchemy import Engine, text
from sqlmodel import Field, Session, SQLModel, col, select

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


def events_after(engine: Engine, job_id: str, seq: int, limit: int = 200) -> list[JobEvent]:
    """Return up to `limit` events of a job with `seq` greater than the given value, oldest first."""
    with Session(engine) as session:
        statement = (
            select(JobEvent)
            .where(JobEvent.job_id == job_id, JobEvent.seq > seq)
            .order_by(col(JobEvent.seq))
            .limit(limit)
        )
        return list(session.exec(statement))


class EventEmitter:
    """Writes job events and throttles the noisy ones.

    Progress events are limited to `progress_per_second` (default 4) per job and the
    latest throttled one is delivered before the next non-progress event. Log events
    sent to SSE are limited to `log_per_second` (default 50); when lines had to be
    dropped a `log_dropped {count}` event reports how many. The log files always
    keep every line (see `app.core.logging`).
    """

    def __init__(
        self,
        engine: Engine,
        job_id: str,
        clock: Callable[[], float] = time.monotonic,
        progress_per_second: float = 4.0,
        log_per_second: int = 50,
    ) -> None:
        self._engine = engine
        self.job_id = job_id
        self._clock = clock
        self._progress_interval = 1.0 / progress_per_second
        self._log_per_second = log_per_second
        self._lock = threading.RLock()
        self._last_progress = float("-inf")
        self._pending_progress: dict[str, Any] | None = None
        self._window_start = float("-inf")
        self._window_count = 0
        self._dropped = 0

    def _write(self, event_type: str, payload: dict[str, Any]) -> None:
        """Insert one event row."""
        insert_event(self._engine, self.job_id, event_type, payload)

    def _flush_progress(self) -> None:
        """Write the latest throttled progress event, if any."""
        if self._pending_progress is not None:
            self._write("progress", self._pending_progress)
            self._pending_progress = None

    def emit(self, event_type: str, payload: dict[str, Any]) -> None:
        """Write one event immediately (after any pending progress and dropped-log notice)."""
        with self._lock:
            self._flush_progress()
            self._flush_dropped()
            self._write(event_type, payload)

    def progress(self, stage: str, done: int, total: int, eta_s: float | None = None) -> None:
        """Write a progress event unless one was written less than a quarter second ago."""
        payload = {"stage": stage, "done": done, "total": total, "eta_s": eta_s}
        with self._lock:
            now = self._clock()
            if done >= total or now - self._last_progress >= self._progress_interval:
                self._pending_progress = None
                self._last_progress = now
                self._write("progress", payload)
            else:
                self._pending_progress = payload

    def log(self, record: dict[str, Any]) -> None:
        """Write a `log` event unless the per-second budget is used up (then count it as dropped)."""
        with self._lock:
            now = self._clock()
            if now - self._window_start >= 1.0:
                self._window_start, self._window_count = now, 0
                self._flush_dropped()
            if self._window_count >= self._log_per_second:
                self._dropped += 1
                return
            self._window_count += 1
            self._write("log", record)

    def _flush_dropped(self) -> None:
        """Write a `log_dropped` event for lines that were left out of the stream."""
        if self._dropped:
            self._write("log_dropped", {"count": self._dropped})
            self._dropped = 0

    def flush(self) -> None:
        """Write anything still pending (call when the job ends)."""
        with self._lock:
            self._flush_progress()
            self._flush_dropped()
