"""Worker tests: atomic claim, re-queue after a crash, cancel mid-job and the outcome of a run."""

from __future__ import annotations

import json
import threading
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

from sqlmodel import Session, select

from app.core.config import Settings
from app.core.db import get_engine, session_scope
from app.core.events import JobEvent, events_after
from app.core.ids import new_id
from app.core.secrets import vault
from app.core.timeutil import utcnow
from app.pipeline.definition import JobDefinition, StageSpec
from app.pipeline.stage import JobContext
from app.services.jobs import repository
from app.services.jobs.models import Job, JobItem
from app.services.models.sources.roboflow.detector import RoboflowDetector
from app.shared.types import Detector
from app.worker.pipeline_worker import PipelineWorker
from app.worker.reaper import reap
from app.worker.supervisor import Supervisor
from tests.support import FakeClient, bus_result, create_import, enqueue_job, make_definition


def add_queued(settings: Settings, count: int, priority: int = 0) -> list[str]:
    """Insert bare queued jobs and return their ids."""
    ids = []
    with session_scope(get_engine(settings)) as session:
        for index in range(count):
            job = Job(id=new_id("job"), priority=priority, created_at=utcnow() + timedelta(milliseconds=index))
            session.add(job)
            ids.append(job.id)
    return ids


def test_two_workers_never_claim_the_same_job(settings: Settings) -> None:
    """Threads racing on one queue each get distinct jobs and together drain it."""
    engine = get_engine(settings)
    expected = set(add_queued(settings, 40))
    claimed: list[str] = []
    lock = threading.Lock()

    def worker(name: str) -> None:
        while (job_id := repository.claim_next(engine, name)) is not None:
            with lock:
                claimed.append(job_id)

    threads = [threading.Thread(target=worker, args=(f"w{index}",)) for index in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(claimed) == len(set(claimed)) == 40
    assert set(claimed) == expected


def test_claim_order_is_priority_then_age(settings: Settings) -> None:
    """Higher priority first, then the oldest."""
    engine = get_engine(settings)
    low = add_queued(settings, 2)
    high = add_queued(settings, 1, priority=5)
    order = [repository.claim_next(engine, "w") for _ in range(3)]
    assert order == [high[0], low[0], low[1]]
    assert repository.claim_next(engine, "w") is None


def test_claim_sets_running_state(settings: Settings) -> None:
    """A claimed job is `running` with worker id, start time and heartbeat."""
    engine = get_engine(settings)
    (job_id,) = add_queued(settings, 1)
    assert repository.claim_next(engine, "w-1") == job_id
    with Session(engine) as session:
        job = session.get(Job, job_id)
        assert job and (job.status, job.worker_id) == ("running", "w-1")
        assert job.started_at and job.heartbeat_at


def test_stale_running_job_is_requeued_then_failed(settings: Settings) -> None:
    """A dead worker's job goes back to the queue; after `max_attempts` it fails with `worker_lost`."""
    engine = get_engine(settings)
    (job_id,) = add_queued(settings, 1)
    for expected_attempt in (1, 2):
        repository.claim_next(engine, "dead", now=utcnow() - timedelta(minutes=5))
        assert reap(engine, settings) == ([job_id], [])
        with Session(engine) as session:
            job = session.get(Job, job_id)
            assert job and (job.status, job.attempt, job.worker_id) == ("queued", expected_attempt, None)
    repository.claim_next(engine, "dead", now=utcnow() - timedelta(minutes=5))
    assert reap(engine, settings) == ([], [job_id])
    with Session(engine) as session:
        job = session.get(Job, job_id)
        assert job and job.status == "failed" and "worker_lost" in (job.summary_json or "")
    statuses = [json.loads(e.payload_json).get("status") for e in events_after(engine, job_id, 0)]
    assert statuses == ["queued", "queued", "failed"]


def test_fresh_heartbeat_is_not_reaped_but_start_up_recovery_is_unconditional(settings: Settings) -> None:
    """The reaper leaves live jobs alone; supervisor start-up re-queues every `running` job."""
    engine = get_engine(settings)
    (job_id,) = add_queued(settings, 1)
    repository.claim_next(engine, "alive")
    assert reap(engine, settings) == ([], [])
    supervisor = Supervisor(settings, worker_count=0)
    supervisor.start()
    with Session(engine) as session:
        job = session.get(Job, job_id)
        assert job and job.status == "queued" and job.attempt == 1
    assert supervisor.engine is engine


def test_finish_is_fenced_on_worker_id(settings: Settings) -> None:
    """A worker that lost its job cannot write its outcome."""
    engine = get_engine(settings)
    (job_id,) = add_queued(settings, 1)
    repository.claim_next(engine, "owner")
    assert repository.finish(engine, job_id, "intruder", "completed", {}) is False
    assert repository.finish(engine, job_id, "owner", "completed", {"ok": True}) is True
    assert repository.heartbeat(engine, job_id, "owner") is False


def run_job(settings: Settings, import_id: str, factory: Any = None, definition: JobDefinition | None = None) -> str:
    """Enqueue a job and run it to the end in this process."""
    job_id = enqueue_job(settings, import_id, definition)
    PipelineWorker(settings, worker_id="test", detector_factory=factory, tick_s=0.02).run_once()
    return job_id


def fake_factory(_config: Any, _ctx: JobContext) -> Detector:
    """Always answer with one bus box."""
    return RoboflowDetector(FakeClient(bus_result()))


def test_worker_runs_a_job_to_completion(settings: Settings) -> None:
    """A queued job ends `completed` with summary, items, dataset, logs and ordered events."""
    import_id = create_import(settings, ["a.png", "b.png", "c.png"])
    job_id = run_job(settings, import_id, fake_factory, make_definition(ratios=(0.6, 0.2, 0.2)))
    engine = get_engine(settings)
    with Session(engine) as session:
        job = session.get(Job, job_id)
        assert job and job.status == "completed" and job.finished_at
        summary = json.loads(job.summary_json or "{}")
        assert summary["processed_images"] == 3 and summary["classes"] == ["bus"]
        assert len(session.exec(select(JobItem).where(JobItem.job_id == job_id)).all()) == 3
    job_dir = settings.jobs_dir / job_id
    assert (job_dir / "dataset" / "data.yaml").exists()
    assert (job_dir / "stats" / "summary.json").exists()
    assert {"job.jsonl", "job.txt", "detect.txt", "validate.txt", "import.txt", "split.txt", "export.txt"} <= {
        path.name for path in (job_dir / "logs").iterdir()
    }
    events = events_after(engine, job_id, 0, limit=1000)
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    statuses = [json.loads(e.payload_json)["status"] for e in events if e.type == "job_status"]
    assert statuses == ["running", "completed"]
    assert {"stage_started", "stage_finished", "progress", "log"} <= {e.type for e in events}


def test_cancel_mid_job(settings: Settings) -> None:
    """Setting the cancel flag while images are processed ends the job `cancelled` without a dataset."""
    import_id = create_import(settings, [f"img{i}.png" for i in range(30)])
    holder: dict[str, str] = {}
    engine = get_engine(settings)

    class SlowDetector(RoboflowDetector):
        calls = 0

        def predict(self, image_path: Path, params: Any) -> Any:
            SlowDetector.calls += 1
            if SlowDetector.calls == 3:
                with session_scope(engine) as session:
                    repository.request_cancel(session, holder["id"])
            time.sleep(0.05)
            return super().predict(image_path, params)

    job_id = enqueue_job(settings, import_id)
    holder["id"] = job_id
    worker = PipelineWorker(
        settings, worker_id="test", tick_s=0.02, detector_factory=lambda *_: SlowDetector(FakeClient())
    )
    worker.run_once()
    with Session(engine) as session:
        job = session.get(Job, job_id)
        assert job and job.status == "cancelled"
    assert SlowDetector.calls < 30
    assert not (settings.jobs_dir / job_id / "dataset" / "data.yaml").exists()
    statuses = [
        json.loads(e.payload_json)["status"] for e in events_after(engine, job_id, 0, 1000) if e.type == "job_status"
    ]
    assert statuses[-1] == "cancelled"


def test_missing_runtime_key_fails_with_roboflow_key_required(settings: Settings) -> None:
    """After a restart the run-time key is gone; the job fails with the documented code."""
    vault.clear()
    import_id = create_import(settings, ["a.png"])
    definition = JobDefinition(
        stages=[
            StageSpec(name="validate"),
            StageSpec(name="detect", config={"roboflow": {"api_key": "runtime"}}),
            StageSpec(name="split", config={"train": 1.0, "val": 0.0, "test": 0.0}),
            StageSpec(name="export"),
        ]
    )
    job_id = run_job(settings, import_id, None, definition)
    with Session(get_engine(settings)) as session:
        job = session.get(Job, job_id)
        assert job and job.status == "failed"
        assert json.loads(job.summary_json or "{}")["error_code"] == "roboflow_key_required"


def test_unexpected_error_fails_the_job_but_not_the_worker(settings: Settings) -> None:
    """A crashing detector factory becomes a failed job with `internal_error`; the worker keeps running."""

    def boom(*_: Any) -> Detector:
        raise RuntimeError("boom")

    import_id = create_import(settings, ["a.png"])
    job_id = run_job(settings, import_id, boom)
    with Session(get_engine(settings)) as session:
        job = session.get(Job, job_id)
        assert job and job.status == "failed"
        assert json.loads(job.summary_json or "{}")["error_code"] == "internal_error"
    assert PipelineWorker(settings).run_once() is False


def test_monitor_refreshes_heartbeat_and_emits_resources(settings: Settings) -> None:
    """While a job runs the heartbeat moves forward and `resources` events are published."""
    settings.heartbeat_interval_s = 0.05
    import_id = create_import(settings, [f"s{i}.png" for i in range(25)])
    engine = get_engine(settings)

    class SlowClient(FakeClient):
        def run_image(self, image_path: Path) -> Any:
            time.sleep(0.12)
            return super().run_image(image_path)

    job_id = enqueue_job(settings, import_id)
    PipelineWorker(
        settings, worker_id="beat", tick_s=0.02, detector_factory=lambda *_: RoboflowDetector(SlowClient())
    ).run_once()
    with Session(engine) as session:
        job = session.get(Job, job_id)
        assert job and job.heartbeat_at and job.started_at and job.heartbeat_at > job.started_at
        assert session.exec(select(JobEvent).where(JobEvent.job_id == job_id, JobEvent.type == "resources")).first()
