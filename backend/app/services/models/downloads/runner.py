"""Runs one download: check the source, fetch each file with resume, verify sha256, mark the model ready.

Docs: 03-local-models/DOWNLOAD-AND-CACHE section 3. A token is passed in as an argument, registered for log
redaction while the download runs and never stored.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from collections.abc import Callable
from typing import Any

from pydantic import SecretStr
from sqlalchemy import Engine

from app.core.config import Settings
from app.core.db import session_scope
from app.core.events import insert_event
from app.core.logging import redact, register_secret, unregister_secret
from app.services.models.cache import store
from app.services.models.catalog import loader
from app.services.models.catalog.schema import CatalogEntry, CatalogFile
from app.services.models.downloads import repository
from app.services.models.providers.base import ModelProvider, NetworkError, ProviderError, RemoteFile
from app.services.models.providers.registry import get_provider
from app.shared.hashing import file_sha256

log = logging.getLogger("annotationflow.downloads")

NETWORK_RETRIES = 3
PROGRESS_INTERVAL_S = 0.25
CONTROL_INTERVAL_S = 0.25
ProviderFactory = Callable[[str], ModelProvider]


class _Stopped(Exception):
    """The user paused or cancelled."""


class _Failed(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class DownloadRun:
    """State of one running download."""

    def __init__(
        self,
        settings: Settings,
        engine: Engine,
        download_id: str,
        entry: CatalogEntry,
        token: SecretStr | None,
        provider: ModelProvider,
        backoff_s: float,
    ) -> None:
        self.settings = settings
        self.engine = engine
        self.download_id = download_id
        self.entry = entry
        self.token = token
        self.provider = provider
        self.backoff_s = backoff_s
        self.done_bytes = 0
        self.files_done = 0
        self._last_progress = 0.0
        self._last_control = 0.0
        self._requested: str | None = None
        self._started = time.monotonic()
        self._start_bytes: int | None = None

    def emit(self, event_type: str, payload: dict[str, Any]) -> None:
        """Write one event of this download."""
        insert_event(self.engine, self.download_id, event_type, payload)

    def requested(self, force: bool = False) -> str | None:
        """The pause or cancel request, polled at most four times a second."""
        now = time.monotonic()
        if force or now - self._last_control >= CONTROL_INTERVAL_S:
            self._last_control = now
            row = repository.get(self.engine, self.download_id)
            self._requested = "cancel" if row is None else row.requested
        return self._requested

    def progress(self, file: CatalogFile, in_file: int, force: bool = False) -> None:
        """Store and publish the byte count (at most four times a second)."""
        now = time.monotonic()
        total_now = self.done_bytes + in_file
        if self._start_bytes is None:
            self._start_bytes = total_now
        if not force and now - self._last_progress < PROGRESS_INTERVAL_S:
            return
        self._last_progress = now
        speed = (total_now - self._start_bytes) / max(now - self._started, 1e-6)
        total = self.entry.size_bytes
        repository.patch(self.engine, self.download_id, bytes_done=total_now, files_done=self.files_done)
        self.emit(
            "progress",
            {
                "file": file.path,
                "bytes_done": total_now,
                "bytes_total": total,
                "speed_bps": round(speed),
                "eta_s": round((total - total_now) / speed, 1) if speed > 0 else None,
                "files_done": self.files_done,
                "files_total": len(self.entry.files),
            },
        )

    def check_source(self) -> None:
        """Compare what the platform reports with the catalog; never trust a silent change."""
        remote = [RemoteFile(f.path, f.remote, f.size, f.sha256) for f in self.entry.files]
        reported = {f.path: f for f in self.provider.resolve(self.entry.source, remote, self.token)}
        for file in self.entry.files:
            item = reported.get(file.path)
            if item is None or (item.size is not None and item.size != file.size):
                raise _Failed("catalog_mismatch", f"{file.path} changed at the source.")
            if item.sha256 is not None and item.sha256 != file.sha256:
                raise _Failed("catalog_mismatch", f"{file.path} changed at the source.")

    def check_disk(self) -> None:
        """There must be room for what is still missing."""
        have = store.folder_size(store.partial_dir(self.settings, self.entry))
        have += store.folder_size(store.model_dir(self.settings, self.entry))
        needed = max(self.entry.size_bytes - have, 0)
        self.settings.effective_models_dir.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(self.settings.effective_models_dir).free < needed:
            raise _Failed("disk_full", "There is not enough free disk space.")

    def fetch_file(self, file: CatalogFile) -> None:
        """Fetch, verify and move one file; a bad checksum is retried once."""
        final = store.model_dir(self.settings, self.entry) / file.path
        if final.is_file() and final.stat().st_size == file.size and file_sha256(final) == file.sha256:
            return
        part = store.partial_dir(self.settings, self.entry) / f"{file.path}.part"
        remote = RemoteFile(file.path, file.remote, file.size, file.sha256)
        bad_checksums = failures = 0
        while True:
            try:
                self.provider.fetch(
                    self.entry.source,
                    remote,
                    part,
                    token=self.token,
                    on_progress=lambda n: self.progress(file, n),
                    should_stop=lambda: self.requested() is not None,
                )
            except NetworkError:
                failures += 1
                if failures > NETWORK_RETRIES:
                    raise
                time.sleep(self.backoff_s * failures)
                continue
            if self.requested(force=True) is not None:
                raise _Stopped
            if part.is_file() and part.stat().st_size == file.size and file_sha256(part) == file.sha256:
                break
            part.unlink(missing_ok=True)
            bad_checksums += 1
            if bad_checksums > 1:
                raise _Failed("checksum_mismatch", f"{file.path} does not match its checksum.")
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(part, final)

    def run(self) -> None:
        """Fetch every file and mark the model ready."""
        self.check_source()
        self.check_disk()
        for file in self.entry.files:
            if self.requested(force=True) is not None:
                raise _Stopped
            self.fetch_file(file)
            self.files_done += 1
            self.done_bytes += file.size
            self.progress(file, 0, force=True)
        with session_scope(self.engine) as session:
            record = store.row_for(session, self.entry.id)
            if record is None:
                raise _Failed("not_found", "The model was removed during the download.")
            store.mark_ready(session, self.settings, self.entry, record)
        shutil.rmtree(store.partial_root(self.settings) / self.entry.id, ignore_errors=True)


def finish(engine: Engine, download_id: str, status: str, error_code: str | None = None) -> None:
    """Set the end state of a download and publish it."""
    repository.patch(engine, download_id, status=status, error_code=error_code, requested=None)
    insert_event(engine, download_id, "status", {"status": status, "error_code": error_code})


def discard_partial(settings: Settings, engine: Engine, catalog_id: str) -> None:
    """Delete partial files and a model row that has nothing finished."""
    shutil.rmtree(store.partial_root(settings) / catalog_id, ignore_errors=True)
    with session_scope(engine) as session:
        record = store.row_for(session, catalog_id)
        if record is not None and record.state != "ready":
            store.delete_model(session, settings, record)


def run_download(
    settings: Settings,
    engine: Engine,
    download_id: str,
    token: SecretStr | None = None,
    provider_factory: ProviderFactory = get_provider,
    backoff_s: float = 2.0,
) -> None:
    """Run a claimed download to `completed`, `paused`, `cancelled` or `failed`. Never raises."""
    row = repository.get(engine, download_id)
    if row is None:
        return
    entry = loader.find(row.catalog_id)
    if entry is None:
        finish(engine, download_id, "failed", "not_found")
        return
    secret = token.get_secret_value() if token else None
    register_secret(secret)
    insert_event(engine, download_id, "status", {"status": "running", "error_code": None})
    try:
        if row.needs_token and token is None:
            finish(engine, download_id, "paused", "token_required")
            return
        run = DownloadRun(
            settings, engine, download_id, entry, token, provider_factory(entry.source.provider), backoff_s
        )
        try:
            run.run()
        except _Stopped:
            current = repository.get(engine, download_id)
            if current is not None and current.requested == "cancel":
                finish(engine, download_id, "cancelled")
                if current.delete_partial:
                    discard_partial(settings, engine, entry.id)
            else:
                finish(engine, download_id, "paused")
            return
        finish(engine, download_id, "completed")
    except NetworkError:
        finish(engine, download_id, "paused", "network_error")
    except ProviderError as error:
        log.warning("download %s failed: %s", download_id, redact(str(error)))
        finish(engine, download_id, "failed", error.code)
    except _Failed as error:
        log.warning("download %s failed: %s", download_id, error)
        finish(engine, download_id, "failed", error.code)
    except OSError as error:
        log.warning("download %s failed: %s", download_id, redact(str(error)))
        finish(engine, download_id, "failed", "disk_full" if error.errno == 28 else "download_failed")
    except Exception as error:  # keep the worker alive
        log.error("download %s failed: %s", download_id, redact(f"{type(error).__name__}: {error}"))
        finish(engine, download_id, "failed", "download_failed")
    finally:
        unregister_secret(secret)
