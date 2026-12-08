"""Import worker: claims queued imports (folder, archive, Google Drive, video) and runs them.

It runs as a thread next to the pipeline worker inside each worker process, so a
long download or video extraction never blocks a detection job.
"""

from __future__ import annotations

import os
import threading

from sqlalchemy import Engine

from app.core.config import Settings
from app.core.db import get_engine
from app.services.imports import repository, runner


class ImportWorker:
    """Runs queued imports one at a time.

    Args:
        settings: Application settings.
        engine: Database engine; resolved from settings when omitted.
    """

    def __init__(self, settings: Settings, engine: Engine | None = None) -> None:
        self.settings = settings
        self.engine = engine or get_engine(settings)
        self.worker_id = f"iw-{os.getpid()}"

    def run_once(self) -> bool:
        """Claim and run one import. Returns `False` when the queue was empty."""
        import_id = repository.claim_next(self.engine)
        if import_id is None:
            return False
        runner.run_import(self.settings, import_id, self.engine)
        return True

    def run_forever(self, stop: threading.Event) -> None:
        """Poll the queue until `stop` is set."""
        while not stop.is_set():
            if not self.run_once():
                stop.wait(self.settings.claim_poll_interval_s)

    def start_thread(self, stop: threading.Event) -> threading.Thread:
        """Start `run_forever` in a daemon thread and return it."""
        thread = threading.Thread(target=self.run_forever, args=(stop,), daemon=True, name=self.worker_id)
        thread.start()
        return thread
