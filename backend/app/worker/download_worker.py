"""Download worker: claims queued model downloads and runs them one at a time.

It runs as a thread in the first worker process. A token reaches it in memory only (D18): it is taken once from
the API through the loopback-only hand-off, and a download that was interrupted asks for it again.
"""

from __future__ import annotations

import os
import threading

from pydantic import SecretStr
from sqlalchemy import Engine

from app.core.config import Settings
from app.core.db import get_engine
from app.core.secrets import take_job_secrets
from app.services.models.downloads import repository, runner
from app.services.models.downloads.controller import TOKEN_KEY


class DownloadWorker:
    """Runs queued downloads.

    Args:
        settings: Application settings.
        engine: Database engine; resolved from settings when omitted.
    """

    def __init__(self, settings: Settings, engine: Engine | None = None) -> None:
        self.settings = settings
        self.engine = engine or get_engine(settings)
        self.worker_id = f"dw-{os.getpid()}"

    def run_once(self) -> bool:
        """Claim and run one download. Returns `False` when the queue was empty."""
        download_id = repository.claim_next(self.engine)
        if download_id is None:
            return False
        value = take_job_secrets(self.settings, download_id).get(TOKEN_KEY)
        runner.run_download(self.settings, self.engine, download_id, SecretStr(value) if value else None)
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
