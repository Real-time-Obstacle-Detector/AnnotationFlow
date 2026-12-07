"""Pipeline worker: claims a job, runs its stage graph and records the outcome.

One `PipelineWorker` handles one job at a time. While a job runs, a monitor thread
refreshes the heartbeat, watches the cancel flag and publishes resource samples.
All writes of the outcome are fenced on `worker_id`, so a worker that was declared
dead by the reaper cannot overwrite a re-queued job.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any

import psutil
from sqlalchemy import Engine
from sqlmodel import Session

from app.core.config import Settings
from app.core.db import get_engine
from app.core.errors import ApiError
from app.core.events import EventEmitter, insert_event
from app.core.logging import JobLogger, register_secret, unregister_secret
from app.core.ports import imports_port
from app.core.secrets import take_job_secrets
from app.pipeline.definition import ROBOFLOW_KEY, JobDefinition
from app.pipeline.errors import JobCancelled, StageFailure
from app.pipeline.runner import RunResult, dump_json, run_pipeline
from app.pipeline.stage import DetectorFactory, JobContext
from app.services.jobs import repository
from app.services.jobs.models import Job, JobItem


def _uses_runtime_key(definition: JobDefinition) -> bool:
    """Return whether a detect stage expects the key to be held in memory for this run."""
    return any(
        spec.name == "detect" and (spec.config.get("roboflow") or {}).get("api_key") == "runtime"
        for spec in definition.stages
    )


class JobMonitor(threading.Thread):
    """Background thread of a running job: heartbeat, cancel polling and resource samples."""

    def __init__(
        self,
        engine: Engine,
        job_id: str,
        worker_id: str,
        emitter: EventEmitter,
        heartbeat_interval_s: float,
        tick_s: float,
    ) -> None:
        super().__init__(daemon=True, name=f"monitor-{job_id}")
        self._engine = engine
        self._job_id = job_id
        self._worker_id = worker_id
        self._emitter = emitter
        self._heartbeat_interval = heartbeat_interval_s
        self._tick = tick_s
        self._stop_event = threading.Event()
        self.cancel_flag = threading.Event()
        self.lost = threading.Event()
        self._process = psutil.Process(os.getpid())

    def stop(self) -> None:
        """Ask the thread to end and wait for it."""
        self._stop_event.set()
        self.join(timeout=5)

    def run(self) -> None:
        """Loop until stopped."""
        last_beat = last_resources = 0.0
        elapsed = 0.0
        while not self._stop_event.wait(self._tick):
            elapsed += self._tick
            try:
                if repository.cancel_requested(self._engine, self._job_id):
                    self.cancel_flag.set()
                if elapsed - last_beat >= self._heartbeat_interval:
                    last_beat = elapsed
                    if not repository.heartbeat(self._engine, self._job_id, self._worker_id):
                        self.lost.set()
                if elapsed - last_resources >= 2.0:
                    last_resources = elapsed
                    self._emitter.emit(
                        "resources",
                        {
                            "cpu_pct": self._process.cpu_percent(interval=None),
                            "rss_mb": round(self._process.memory_info().rss / 1_048_576, 1),
                        },
                    )
            except Exception:  # monitoring must never kill the job
                continue


class PipelineWorker:
    """Runs pipeline jobs from the SQLite queue.

    Args:
        settings: Application settings.
        worker_id: Unique id written to claimed jobs; generated when omitted.
        detector_factory: Optional override used by tests and the inline worker.
        engine: Database engine; resolved from settings when omitted.
        tick_s: Monitor thread period.
    """

    def __init__(
        self,
        settings: Settings,
        worker_id: str | None = None,
        detector_factory: DetectorFactory | None = None,
        engine: Engine | None = None,
        tick_s: float = 0.5,
    ) -> None:
        self.settings = settings
        self.worker_id = worker_id or f"w-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        self.detector_factory = detector_factory
        self.engine = engine or get_engine(settings)
        self.tick_s = tick_s

    def run_once(self) -> bool:
        """Claim and run one job. Returns `False` when the queue was empty."""
        job_id = repository.claim_next(self.engine, self.worker_id)
        if job_id is None:
            return False
        self.execute(job_id)
        return True

    def run_forever(self, stop: threading.Event) -> None:
        """Poll the queue until `stop` is set."""
        while not stop.is_set():
            if not self.run_once():
                stop.wait(self.settings.claim_poll_interval_s)

    def execute(self, job_id: str) -> None:
        """Run a claimed job to a terminal state."""
        with Session(self.engine) as session:
            job = session.get(Job, job_id)
            assert job is not None
            definition = JobDefinition.model_validate_json(job.definition_json)
            job_dir = Path(job.job_dir or self.settings.jobs_dir / job_id)
            attempt = job.attempt

        emitter = EventEmitter(self.engine, job_id)
        logger = JobLogger(job_id, job_dir / "logs", sink=emitter)
        monitor = JobMonitor(
            self.engine, job_id, self.worker_id, emitter, self.settings.heartbeat_interval_s, self.tick_s
        )
        secrets: dict[str, str] = {}
        outcome: tuple[str, dict[str, Any]] = ("failed", {"error_code": "internal_error", "error": "unknown"})
        items_to_store: list[JobItem] = []
        try:
            emitter.emit("job_status", {"status": "running", "attempt": attempt})
            monitor.start()
            files, groups = self._input_files(definition)
            logger.info(
                "#job",
                f"job started with {len(files)} images",
                stage="job",
                data={"event": "job_started", "total_images": len(files), "attempt": attempt},
            )
            if _uses_runtime_key(definition):
                secrets = take_job_secrets(self.settings, job_id)
                register_secret(secrets.get(ROBOFLOW_KEY))
            ctx = JobContext(
                job_id=job_id,
                job_dir=job_dir,
                settings=self.settings,
                logger=logger,
                emitter=emitter,
                secrets=secrets,
                input_files=files,
                input_groups=groups,
                cancel_check=lambda: monitor.cancel_flag.is_set() or monitor.lost.is_set(),
                detector_factory=self.detector_factory,
            )
            dump_json(job_dir / "job.json", {"id": job_id, "definition": json.loads(definition.model_dump_json())})
            result = run_pipeline(definition, ctx)
            dump_json(job_dir / "stats" / "summary.json", result.summary)
            items_to_store = self._job_items(job_id, result)
            logger.info(
                "#job",
                "job completed",
                stage="job",
                data={"event": "job_completed", **{k: v for k, v in result.summary.items() if k != "timings_s"}},
            )
            outcome = ("completed", result.summary)
        except JobCancelled:
            if monitor.lost.is_set() and not monitor.cancel_flag.is_set():
                logger.warning("#job", "job abandoned: another worker took over", stage="job")
                outcome = ("abandoned", {})
            else:
                logger.warning("#job", "job cancelled", stage="job", data={"event": "job_cancelled"})
                outcome = ("cancelled", {"cancelled": True})
        except (StageFailure, ApiError) as error:
            code = error.code
            message = error.message
            logger.error(
                "#job", f"job failed: {message}", stage="job", data={"event": "job_failed", "error_code": code}
            )
            outcome = ("failed", {"error_code": code, "error": message})
        except Exception as error:  # last resort: record and keep the worker alive
            logger.error("#job", f"job failed: {error}", stage="job", data={"event": "job_failed"})
            outcome = ("failed", {"error_code": "internal_error", "error": f"{type(error).__name__}: {error}"})
        finally:
            monitor.stop()
            unregister_secret(secrets.get(ROBOFLOW_KEY))
            status, summary = outcome
            if status != "abandoned":
                emitter.emit("job_status", {"status": status, "attempt": attempt, **self._error_fields(summary)})
                emitter.flush()
                if items_to_store:
                    repository.replace_items(self.engine, job_id, items_to_store)
                repository.finish(self.engine, job_id, self.worker_id, status, self._redact_summary(summary))
            logger.close()

    @staticmethod
    def _error_fields(summary: dict[str, Any]) -> dict[str, Any]:
        """Return the error fields of a failure summary for the status event."""
        return {key: summary[key] for key in ("error_code",) if key in summary}

    @staticmethod
    def _redact_summary(summary: dict[str, Any]) -> dict[str, Any]:
        """Redact secrets inside the error text before it is stored."""
        from app.core.logging import redact_obj

        redacted = redact_obj(summary)
        assert isinstance(redacted, dict)
        return redacted

    def _input_files(self, definition: JobDefinition) -> tuple[list[Path], dict[str, str]]:
        """Resolve the import files of the job's `source` and their group ids."""
        import_id = definition.source.import_id if definition.source else None
        if not import_id:
            raise StageFailure("source_required", "The job has no import to read.")
        port = imports_port()
        if port.get(self.settings, import_id) is None:
            raise StageFailure("import_not_found", f"Import '{import_id}' was not found.")
        return port.list_files(self.settings, import_id), port.file_groups(self.settings, import_id)

    @staticmethod
    def _job_items(job_id: str, result: RunResult) -> list[JobItem]:
        """Convert the final working set to `job_items` rows."""
        return [
            JobItem(
                job_id=job_id,
                item_id=item.item_id,
                source_id=item.source_id,
                variant=item.variant,
                split=item.split,
                status=item.status,
                reason=item.reason,
                width=item.width,
                height=item.height,
                bytes=item.bytes,
                n_detections=len(item.detections),
            )
            for item in result.items
        ]


def announce_queued(engine: Engine, job_id: str, attempt: int = 0) -> None:
    """Write the first `job_status` event of a job (used by the API right after enqueue)."""
    insert_event(engine, job_id, "job_status", {"status": "queued", "attempt": attempt})
