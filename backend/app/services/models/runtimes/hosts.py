"""Pool of running runtime hosts: reuse across jobs, idle shutdown and a registry other processes can read.

One host holds one loaded model. A detect stage `acquire`s a host and `release`s it when the job ends; the host
stays loaded until `host_idle_timeout_s` passes without a lease (default five minutes) or the user clicks Unload.
Every host also writes `<home>/runtimes/hosts/<host_id>.json` so the API can list and stop hosts that live in a
worker process.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import psutil

from app.core.config import Settings
from app.core.ids import new_id
from app.core.timeutil import iso_z, utcnow
from app.services.models.runtimes import paths
from app.services.models.runtimes.host_client import RuntimeHostClient
from app.services.models.runtimes.installer import refresh_host_code
from app.services.models.runtimes.launcher import launch_for


@dataclass
class HostEntry:
    """One running host and who is using it."""

    host_id: str
    runtime: str
    model_id: str
    device: str
    key: tuple[str, str, str, str]
    client: RuntimeHostClient
    load_info: dict[str, Any]
    leases: int = 0
    last_used: float = field(default_factory=time.monotonic)


def spec_fingerprint(payload: dict[str, Any]) -> str:
    """Stable hash of a spec payload, so a changed spec never reuses an old host."""
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


class HostPool:
    """Thread-safe pool of hosts keyed by `(runtime, model_id, device, spec fingerprint)`."""

    def __init__(self, idle_timeout_s: float = 300.0) -> None:
        self.idle_timeout_s = idle_timeout_s
        self._entries: dict[str, HostEntry] = {}
        self._lock = threading.RLock()
        self._reaper: threading.Thread | None = None

    def acquire(
        self,
        settings: Settings,
        runtime: str,
        model_id: str,
        spec_payload: dict[str, Any],
        device: str,
        on_log: Any = None,
    ) -> HostEntry:
        """Return a loaded host for the model, starting one if none is reusable. The caller must `release` it."""
        key = (runtime, model_id, device, spec_fingerprint(spec_payload))
        with self._lock:
            for entry in self._entries.values():
                if entry.key == key and entry.client.alive:
                    entry.leases += 1
                    entry.client.restarts = 0  # each lease gets its own one-restart budget
                    entry.last_used = time.monotonic()
                    return entry
            refresh_host_code(paths.code_dir(settings, runtime))
            client = RuntimeHostClient(launch_for(settings, runtime), on_log=on_log)
            try:
                client.start()
                info = client.load(spec_payload, device)
            except BaseException:
                client.stop()
                raise
            entry = HostEntry(new_id("h"), runtime, model_id, device, key, client, info, leases=1)
            self._entries[entry.host_id] = entry
            self._write_registry(settings, entry)
            self._ensure_reaper(settings)
            return entry

    def release(self, entry: HostEntry) -> None:
        """Give a host back; it stays loaded until it has been idle for the timeout."""
        with self._lock:
            entry.leases = max(0, entry.leases - 1)
            entry.last_used = time.monotonic()

    def stop(self, settings: Settings, host_id: str) -> bool:
        """Stop a host of this process; returns `False` when it is not in this pool."""
        with self._lock:
            entry = self._entries.pop(host_id, None)
        if entry is None:
            return False
        entry.client.stop()
        self._remove_registry(settings, host_id)
        return True

    def stop_all(self, settings: Settings) -> None:
        """Stop every host of this process."""
        for host_id in list(self._entries):
            self.stop(settings, host_id)

    def reap_idle(self, settings: Settings, now: float | None = None) -> list[str]:
        """Stop hosts that have no lease and have been idle longer than the timeout; returns their ids."""
        now = time.monotonic() if now is None else now
        with self._lock:
            idle = [
                entry.host_id
                for entry in self._entries.values()
                if (entry.leases == 0 and now - entry.last_used >= self.idle_timeout_s) or not entry.client.alive
            ]
        for host_id in idle:
            self.stop(settings, host_id)
        return idle

    def local_idle_seconds(self, host_id: str) -> float | None:
        """Idle seconds of a host of this process, or `None` when unknown or in use."""
        entry = self._entries.get(host_id)
        if entry is None or entry.leases > 0:
            return None
        return round(time.monotonic() - entry.last_used, 1)

    def _ensure_reaper(self, settings: Settings) -> None:
        """Start the background thread that stops idle hosts."""
        if self._reaper is not None and self._reaper.is_alive():
            return
        interval = max(1.0, min(30.0, self.idle_timeout_s / 2))

        def loop() -> None:
            while self._entries:
                time.sleep(interval)
                with contextlib.suppress(Exception):
                    self.reap_idle(settings)

        self._reaper = threading.Thread(target=loop, daemon=True, name="host-reaper")
        self._reaper.start()

    def _write_registry(self, settings: Settings, entry: HostEntry) -> None:
        """Record the host so other processes can list it."""
        folder = paths.hosts_dir(settings)
        folder.mkdir(parents=True, exist_ok=True)
        record = {
            "host_id": entry.host_id,
            "runtime": entry.runtime,
            "model_id": entry.model_id,
            "pid": entry.client.pid,
            "device": entry.load_info.get("device", entry.device),
            "owner_pid": os.getpid(),
            "started_at": iso_z(utcnow()),
        }
        (folder / f"{entry.host_id}.json").write_text(json.dumps(record), encoding="utf-8")

    @staticmethod
    def _remove_registry(settings: Settings, host_id: str) -> None:
        """Delete a host's registry file."""
        with contextlib.suppress(FileNotFoundError):
            (paths.hosts_dir(settings) / f"{host_id}.json").unlink()


_pool = HostPool()


def get_pool(settings: Settings | None = None) -> HostPool:
    """Return the process-wide pool, applying the configured idle timeout."""
    if settings is not None:
        _pool.idle_timeout_s = settings.host_idle_timeout_s
    return _pool


def list_hosts(settings: Settings) -> list[dict[str, Any]]:
    """List running hosts of every process from the registry, dropping entries whose process is gone."""
    folder = paths.hosts_dir(settings)
    items: list[dict[str, Any]] = []
    if not folder.is_dir():
        return items
    for file in sorted(folder.glob("h_*.json")):
        try:
            record = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        pid = record.get("pid")
        if not isinstance(pid, int) or not psutil.pid_exists(pid):
            with contextlib.suppress(OSError):
                file.unlink()
            continue
        try:
            rss = round(psutil.Process(pid).memory_info().rss / 1_048_576)
        except psutil.Error:
            rss = None
        items.append(
            {
                "host_id": record["host_id"],
                "runtime": record["runtime"],
                "model_id": record["model_id"],
                "pid": pid,
                "device": record.get("device"),
                "rss_mb": rss,
                "idle_s": _pool.local_idle_seconds(record["host_id"]),
            }
        )
    return items


def stop_host(settings: Settings, host_id: str) -> bool:
    """Stop a host by id, whichever process owns it. Returns `False` when the id is unknown."""
    if _pool.stop(settings, host_id):
        return True
    file = paths.hosts_dir(settings) / f"{host_id}.json"
    if not file.is_file():
        return False
    try:
        record = json.loads(file.read_text(encoding="utf-8"))
        process = psutil.Process(int(record["pid"]))
        # Only ever terminate a process that really is one of our hosts.
        if any("runtimes.host" in part for part in process.cmdline()):
            process.terminate()
    except (OSError, ValueError, KeyError, psutil.Error):
        pass
    with contextlib.suppress(OSError):
        file.unlink()
    return True
