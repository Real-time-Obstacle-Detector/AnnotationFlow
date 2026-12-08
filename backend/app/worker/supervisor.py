"""Worker supervisor: starts the pipeline worker processes and keeps them (and the queue) healthy.

On start it re-queues jobs a crashed supervisor left in `running`. While running it
restarts dead worker processes, runs the reaper every `reaper_interval_s` and writes
a heartbeat that `/health` reads to report `worker: alive`.
"""

from __future__ import annotations

import logging
import multiprocessing
import signal
import threading
import time
from multiprocessing.process import BaseProcess
from typing import Any

from app.core.config import Settings
from app.core.db import get_engine
from app.core.timeutil import utcnow
from app.services.imports import repository as import_repository
from app.services.models.downloads import repository as download_repository
from app.services.system import repository as system_repository
from app.worker.download_worker import DownloadWorker
from app.worker.import_worker import ImportWorker
from app.worker.pipeline_worker import PipelineWorker
from app.worker.reaper import reap

log = logging.getLogger("annotationflow.worker")
WORKER_HEARTBEAT_KEY = "worker_heartbeat"


def worker_process_main(settings: Settings, index: int) -> None:
    """Entry point of one pipeline worker process (runs until SIGTERM/SIGINT)."""
    from app.bootstrap import load_models, load_stages, wire_ports

    load_models()
    load_stages()
    wire_ports()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    ImportWorker(settings).start_thread(stop)
    if index == 0:
        DownloadWorker(settings).start_thread(stop)
    PipelineWorker(settings, worker_id=f"pw-{index}-{multiprocessing.current_process().pid}").run_forever(stop)


class Supervisor:
    """Owns the worker processes.

    Args:
        settings: Application settings (worker count, reaper timings).
        worker_count: Number of pipeline workers; defaults to `settings.max_pipeline_workers`.
    """

    def __init__(self, settings: Settings, worker_count: int | None = None) -> None:
        self.settings = settings
        self.worker_count = settings.max_pipeline_workers if worker_count is None else worker_count
        self.engine = get_engine(settings)
        self._context = multiprocessing.get_context("spawn")
        self._processes: dict[int, BaseProcess] = {}
        self._stop = threading.Event()

    def start(self) -> None:
        """Recover orphaned jobs and spawn the workers."""
        requeued, failed = reap(self.engine, self.settings, everything=True)
        requeued_imports = import_repository.requeue_running(self.engine)
        if requeued_imports:
            log.warning("re-queued imports after restart: %s", requeued_imports)
        paused = download_repository.pause_orphans(self.engine)
        if paused:
            log.warning("paused downloads after restart: %s", paused)
        if requeued or failed:
            log.warning("recovered jobs after restart: requeued=%s failed=%s", requeued, failed)
        for index in range(self.worker_count):
            self._spawn(index)
        self._beat()

    def _spawn(self, index: int) -> None:
        """Start (or restart) worker `index`."""
        process: Any = self._context.Process(target=worker_process_main, args=(self.settings, index), daemon=True)
        process.start()
        self._processes[index] = process

    def _beat(self) -> None:
        """Write the supervisor heartbeat used by `/health`."""
        system_repository.set_value(self.engine, WORKER_HEARTBEAT_KEY, utcnow().isoformat())

    def tick(self) -> None:
        """One supervision step: restart dead workers, reap stale jobs, write the heartbeat."""
        for index, process in list(self._processes.items()):
            if not process.is_alive():
                log.warning("worker %s exited with code %s; restarting", index, process.exitcode)
                self._spawn(index)
        reap(self.engine, self.settings)
        self._beat()

    def run(self) -> None:
        """Supervise until SIGINT or SIGTERM, then stop the workers."""
        signal.signal(signal.SIGTERM, lambda *_: self._stop.set())
        signal.signal(signal.SIGINT, lambda *_: self._stop.set())
        self.start()
        try:
            while not self._stop.wait(self.settings.reaper_interval_s):
                self.tick()
        finally:
            self.stop()

    def stop(self) -> None:
        """Terminate every worker process."""
        for process in self._processes.values():
            if process.is_alive():
                process.terminate()
        deadline = time.monotonic() + 10
        for process in self._processes.values():
            process.join(timeout=max(0.0, deadline - time.monotonic()))
