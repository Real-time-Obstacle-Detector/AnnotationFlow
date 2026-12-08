"""Event emitter throttling (LG-03) and the SSE endpoint with `Last-Event-ID` resume (BE-08)."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.core.config import Settings
from app.core.db import get_engine
from app.core.events import EventEmitter, events_after, insert_event
from app.core.sse import parse_last_event_id
from app.services.jobs import repository
from tests.support import create_import, enqueue_job


class Clock:
    """Manually advanced monotonic clock."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_log_events_are_limited_to_50_per_second_and_dropped_lines_are_counted(settings: Settings) -> None:
    """10 000 lines in one second produce 50 `log` events and one `log_dropped` with the rest."""
    engine = get_engine(settings)
    clock = Clock()
    emitter = EventEmitter(engine, "job_1", clock=clock)
    for index in range(10_000):
        emitter.log({"message": f"line {index}"})
    emitter.flush()
    events = events_after(engine, "job_1", 0, limit=100_000)
    logs = [e for e in events if e.type == "log"]
    dropped = [json.loads(e.payload_json)["count"] for e in events if e.type == "log_dropped"]
    assert len(logs) == 50 and dropped == [9_950]
    assert json.loads(logs[0].payload_json)["message"] == "line 0"


def test_budget_refills_each_second(settings: Settings) -> None:
    """After a second passes, new lines flow again and the earlier drops are reported first."""
    engine = get_engine(settings)
    clock = Clock()
    emitter = EventEmitter(engine, "job_1", clock=clock)
    for _ in range(60):
        emitter.log({"message": "a"})
    clock.now = 1.5
    emitter.log({"message": "b"})
    types = [e.type for e in events_after(engine, "job_1", 0, 1000)]
    assert types.count("log") == 51 and types[-2:] == ["log_dropped", "log"]


def test_progress_is_throttled_but_the_last_one_arrives(settings: Settings) -> None:
    """At most four progress events per second; the final `done == total` event is always written."""
    engine = get_engine(settings)
    clock = Clock()
    emitter = EventEmitter(engine, "job_1", clock=clock)
    for done in range(1, 101):
        clock.now += 0.01
        emitter.progress("detect", done, 100)
    events = [json.loads(e.payload_json) for e in events_after(engine, "job_1", 0, 1000) if e.type == "progress"]
    assert len(events) <= 6 and events[-1]["done"] == 100


def test_pending_progress_is_flushed_before_other_events(settings: Settings) -> None:
    """A throttled progress value is written before the next stage event so order is preserved."""
    engine = get_engine(settings)
    clock = Clock()
    emitter = EventEmitter(engine, "job_1", clock=clock)
    emitter.progress("detect", 1, 10)
    clock.now = 0.01
    emitter.progress("detect", 2, 10)
    emitter.emit("stage_finished", {"stage": "detect"})
    kinds = [(e.type, json.loads(e.payload_json).get("done")) for e in events_after(engine, "job_1", 0, 100)]
    assert kinds == [("progress", 1), ("progress", 2), ("stage_finished", None)]


def test_sequence_numbers_are_per_job_and_gapless(settings: Settings) -> None:
    """Each job numbers its events 1, 2, 3 independently."""
    engine = get_engine(settings)
    for job in ("a", "b", "a"):
        insert_event(engine, job, "log", {})
    assert [e.seq for e in events_after(engine, "a", 0)] == [1, 2]
    assert [e.seq for e in events_after(engine, "b", 0)] == [1]


@pytest.mark.parametrize(("raw", "expected"), [(None, 0), ("", 0), ("12", 12), ("abc", 0), ("-4", 0)])
def test_parse_last_event_id(raw: str | None, expected: int) -> None:
    """Malformed ids restart from the beginning."""
    assert parse_last_event_id(raw) == expected


def parse_sse(text: str) -> list[dict[str, str]]:
    """Parse an SSE body into dicts with `id`, `event` and `data` (comments skipped)."""
    events = []
    for block in text.strip().split("\n\n"):
        fields = {}
        for line in block.splitlines():
            if line.startswith(":") or ":" not in line:
                continue
            key, _, value = line.partition(":")
            fields[key] = value.lstrip()
        if fields:
            events.append(fields)
    return events


@pytest.fixture
def finished_job(settings: Settings) -> str:
    """A job in `completed` state with a handful of events."""
    import_id = create_import(settings, ["a.png"])
    job_id = enqueue_job(settings, import_id)
    engine = get_engine(settings)
    repository.claim_next(engine, "w")
    for index in range(5):
        insert_event(engine, job_id, "progress", {"stage": "detect", "done": index, "total": 5})
    repository.finish(engine, job_id, "w", "completed", {})
    return job_id


async def test_stream_until_end_and_resume_with_last_event_id(settings: Settings, finished_job: str) -> None:
    """The stream delivers every event then `end`; reconnecting with an id resumes after it."""
    from app.core.config import get_settings
    from app.main import app

    app.dependency_overrides[get_settings] = lambda: settings
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            full = await client.get(f"/api/v1/jobs/{finished_job}/events")
            assert full.headers["content-type"].startswith("text/event-stream")
            events = parse_sse(full.text)
            assert [e["event"] for e in events][-1] == "end" and events[-1]["data"] == "end"
            ids = [int(e["id"]) for e in events if "id" in e]
            assert ids == sorted(ids) and len(ids) == 5

            resumed = parse_sse(
                (await client.get(f"/api/v1/jobs/{finished_job}/events", headers={"Last-Event-ID": "3"})).text
            )
            assert [int(e["id"]) for e in resumed if "id" in e] == [4, 5]
            assert resumed[-1]["event"] == "end"

            missing = await client.get("/api/v1/jobs/job_nope/events")
            assert missing.status_code == 404 and missing.json()["error"]["code"] == "job_not_found"
    finally:
        app.dependency_overrides.clear()


async def test_live_stream_follows_a_running_job(settings: Settings) -> None:
    """Events written while a client is connected are streamed and the job's end closes the stream."""
    from app.core.config import get_settings
    from app.main import app

    engine = get_engine(settings)
    import_id = create_import(settings, ["a.png"])
    job_id = enqueue_job(settings, import_id)
    repository.claim_next(engine, "w")
    app.dependency_overrides[get_settings] = lambda: settings

    def produce() -> None:
        import time

        for index in range(3):
            time.sleep(0.15)
            insert_event(engine, job_id, "progress", {"stage": "detect", "done": index + 1, "total": 3})
        time.sleep(0.15)
        repository.finish(engine, job_id, "w", "completed", {})

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test", timeout=10
        ) as client:
            producer = asyncio.create_task(asyncio.to_thread(produce))
            response = await asyncio.wait_for(client.get(f"/api/v1/jobs/{job_id}/events"), timeout=10)
            await producer
        events = parse_sse(response.text)
        assert [e["event"] for e in events if "id" in e] == ["progress"] * 3
        assert events[-1]["event"] == "end"
    finally:
        app.dependency_overrides.clear()


def test_is_terminal_tolerates_missing_job(settings: Settings) -> None:
    """`is_terminal` treats a vanished job as finished so streams cannot hang."""
    assert repository.is_terminal(get_engine(settings), "job_gone") is True
