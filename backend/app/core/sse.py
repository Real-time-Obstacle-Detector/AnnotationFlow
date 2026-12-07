"""Server-Sent Events helper: streams a job's `job_events` rows with `Last-Event-ID` resume.

Uses `fastapi.sse` (FastAPI 0.135+). The stream ends with an `end` event once the
job is terminal and every event has been delivered. FastAPI itself sends the
keep-alive comment every 15 seconds. See docs: 01-system-design/03-job-runner section 5.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable

from fastapi.sse import ServerSentEvent
from sqlalchemy import Engine

from app.core.events import events_after


def parse_last_event_id(value: str | None) -> int:
    """Return the numeric `Last-Event-ID`, or 0 when absent or malformed."""
    try:
        return max(0, int(value)) if value else 0
    except ValueError:
        return 0


async def stream_job_events(
    engine: Engine,
    job_id: str,
    last_event_id: str | None,
    is_terminal: Callable[[], bool],
    poll_interval: float = 0.5,
    batch: int = 200,
) -> AsyncIterator[ServerSentEvent]:
    """Yield events after `last_event_id` until the job is terminal and drained.

    Args:
        engine: Database engine (reads happen in a worker thread).
        job_id: Job to stream.
        last_event_id: Value of the `Last-Event-ID` header.
        is_terminal: Returns whether the job has finished (completed, failed or cancelled).
        poll_interval: Seconds to wait between polls when idle.
        batch: Rows read per poll.
    """
    seq = parse_last_event_id(last_event_id)
    while True:
        # Check terminal state first: the worker writes the final events before it
        # flips the status, so "terminal and nothing new" really means drained.
        terminal = await asyncio.to_thread(is_terminal)
        rows = await asyncio.to_thread(events_after, engine, job_id, seq, batch)
        for row in rows:
            seq = row.seq
            yield ServerSentEvent(raw_data=row.payload_json, event=row.type, id=str(row.seq))
        if terminal and not rows:
            yield ServerSentEvent(raw_data="end", event="end")
            return
        if not rows:
            await asyncio.sleep(poll_interval)
