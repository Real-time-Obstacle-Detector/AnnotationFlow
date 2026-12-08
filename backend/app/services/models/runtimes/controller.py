"""Use cases of the runtimes service: list env state, install after confirmation, remove, list and stop hosts."""

from __future__ import annotations

import contextlib
import json
import shutil
import threading
import time
from collections.abc import Callable
from typing import Any

from sqlalchemy import Engine

from app.core.config import Settings
from app.core.errors import ApiError
from app.core.events import insert_event
from app.core.ids import new_id
from app.services.models.runtimes import hosts, installer, paths, repository
from app.services.models.runtimes.schemas import HostList, HostOut, InstallAccepted, RuntimeOut, RuntimeStatusName
from app.shared.model_spec import RUNTIME_NAMES

MIN_FREE_FACTOR = 1.5

_active: dict[str, str] = {}
_active_lock = threading.Lock()
Executor = Callable[[Callable[[], None]], None]


def _thread_executor(work: Callable[[], None]) -> None:
    """Run install work in a daemon thread so the request returns at once."""
    threading.Thread(target=work, daemon=True, name="runtime-install").start()


_executor: Executor = _thread_executor
_install_hooks: dict[str, Any] = {}


def set_install_executor(executor: Executor | None) -> None:
    """Replace how install work is started (tests run it inline)."""
    global _executor
    _executor = executor or _thread_executor


def set_install_hooks(runner: installer.CommandRunner | None = None, smoke: installer.SmokeTest | None = None) -> None:
    """Replace the shell runner and the smoke test of installs (tests); `None` restores the real ones."""
    _install_hooks.clear()
    if runner is not None:
        _install_hooks["runner"] = runner
    if smoke is not None:
        _install_hooks["smoke"] = smoke


def _require_name(name: str) -> None:
    """Raise `404 runtime_unknown` for names that are not runtime envs."""
    if name not in RUNTIME_NAMES:
        raise ApiError("runtime_unknown", f"'{name}' is not a runtime env.", 404, {"name": name})


def read_marker(settings: Settings, name: str) -> dict[str, Any] | None:
    """Read `ready.json` of an env, or `None` when absent or unreadable."""
    try:
        data: dict[str, Any] = json.loads(paths.ready_marker(settings, name).read_text(encoding="utf-8"))
        return data
    except (OSError, ValueError):
        return None


def status_of(settings: Settings, engine: Engine, name: str) -> tuple[RuntimeStatusName, str | None]:
    """Return `(status, error)` of an env.

    `ready` needs the marker file, the interpreter on disk and a matching protocol version. A row that says
    `installing` while no install is running in this process means the app restarted mid-install: `broken`.
    """
    record = repository.get(engine, name)
    with _active_lock:
        running = name in _active
    if running:
        return "installing", None
    if record is not None and record.status == "installing":
        return "broken", "The install was interrupted; install it again."
    marker = read_marker(settings, name)
    if marker is not None and paths.venv_python(settings, name).is_file():
        if marker.get("protocol") != paths.PROTOCOL_VERSION:
            return "broken", "The runtime host protocol changed; reinstall this environment."
        return "ready", None
    if record is not None and record.status == "broken":
        return "broken", record.error_message
    if paths.env_dir(settings, name).exists():
        return "broken", "The environment is incomplete; install it again."
    return "missing", None


def is_ready(settings: Settings, engine: Engine, name: str) -> bool:
    """Whether an env can run hosts."""
    return status_of(settings, engine, name)[0] == "ready"


def describe(settings: Settings, engine: Engine, name: str) -> RuntimeOut:
    """Build the API view of one env."""
    entry = paths.runtime_entry(name)
    status, error = status_of(settings, engine, name)
    record = repository.get(engine, name)
    marker = read_marker(settings, name) if status == "ready" else None
    return RuntimeOut(
        name=name,
        title=str(entry["title"]),
        status=status,
        formats=list(entry["formats"]),
        python=str(marker["python"]) if marker else None,
        size_bytes=record.size_bytes if record and status == "ready" else None,
        packages=dict(marker["packages"]) if marker else None,
        devices=list(marker["devices"]) if marker else None,
        install_size_estimate_mb=None if status == "ready" else int(entry["size_estimate_mb"]),
        accelerator=str(marker["accelerator"]) if marker else None,
        error=error,
        install_id=record.install_id if record and status == "installing" else None,
    )


def list_runtimes(settings: Settings, engine: Engine) -> list[RuntimeOut]:
    """`GET /runtimes`."""
    return [describe(settings, engine, name) for name in RUNTIME_NAMES]


def install(settings: Settings, engine: Engine, name: str, accelerator: str) -> InstallAccepted:
    """`POST /runtimes/{name}/install`: validate, then install in the background.

    Raises:
        ApiError: `404 runtime_unknown`, `409 runtime_installing`, `409 platform_unsupported`, `500 uv_missing`,
            `507 disk_full`.
    """
    _require_name(name)
    resolved = ("cuda" if paths.nvidia_present() else "cpu") if accelerator == "auto" else accelerator
    if paths.platform_key(resolved == "cuda") is None:
        raise ApiError("platform_unsupported", "This operating system or CPU is not supported.", 409)
    if shutil.which("uv") is None and _executor is _thread_executor:
        raise ApiError("uv_missing", "The 'uv' tool was not found on PATH.", 500)
    needed = int(paths.runtime_entry(name)["size_estimate_mb"] * MIN_FREE_FACTOR) * 1_048_576
    settings.home.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(settings.home).free < needed:
        raise ApiError(
            "disk_full", "There is not enough free disk space for this install.", 507, {"needed_bytes": needed}
        )
    install_id = new_id("rt")
    with _active_lock:
        if name in _active:
            raise ApiError(
                "runtime_installing", f"{name} is already being installed.", 409, {"install_id": _active[name]}
            )
        _active[name] = install_id
    repository.start_install(engine, name, install_id, resolved)

    def emit(event_type: str, payload: dict[str, Any]) -> None:
        insert_event(engine, install_id, event_type, payload)

    def work() -> None:
        try:
            installer.install_runtime(settings, engine, name, install_id, resolved, emit, **_install_hooks)
        finally:
            with _active_lock:
                _active.pop(name, None)

    _executor(work)
    return InstallAccepted(job_id=install_id, events_url=f"/api/v1/runtimes/installs/{install_id}/events")


def remove(settings: Settings, engine: Engine, name: str) -> None:
    """`DELETE /runtimes/{name}`: delete the env folder.

    Raises:
        ApiError: `404 runtime_unknown`, `409 runtime_in_use` (a host of this env runs, or it is installing).
    """
    _require_name(name)
    with _active_lock:
        installing = name in _active
    if installing or any(item["runtime"] == name for item in hosts.list_hosts(settings)):
        raise ApiError("runtime_in_use", f"{name} is in use; unload its models first.", 409)
    shutil.rmtree(paths.env_dir(settings, name), ignore_errors=True)
    repository.remove(engine, name)


def install_is_finished(engine: Engine, install_id: str) -> bool:
    """Whether an install's event stream can end: its work is no longer running in this process.

    The worker thread writes the final events and the final status before it leaves `_active`, so a finished
    install has delivered everything.
    """
    with _active_lock:
        return install_id not in _active.values()


def require_install(engine: Engine, install_id: str) -> None:
    """Raise `404 install_not_found` for an unknown install id."""
    if repository.find_by_install(engine, install_id) is None:
        raise ApiError("install_not_found", f"Install '{install_id}' was not found.", 404, {"install_id": install_id})


def list_hosts(settings: Settings) -> HostList:
    """`GET /runtimes/hosts`."""
    return HostList(items=[HostOut(**item) for item in hosts.list_hosts(settings)])


def stop_host(settings: Settings, host_id: str) -> None:
    """`POST /runtimes/hosts/{host_id}/stop`.

    Raises:
        ApiError: `404 host_not_found`.
    """
    if not hosts.stop_host(settings, host_id):
        raise ApiError("host_not_found", f"Host '{host_id}' was not found.", 404, {"host_id": host_id})


_PROBE_TTL_S = 60.0
_probe_cache: dict[str, tuple[float, list[str]]] = {}
_probe: Callable[[Settings, str], dict[str, Any]] = installer.smoke_test


def set_probe(probe: Callable[[Settings, str], dict[str, Any]] | None) -> None:
    """Replace the function that asks a host for its devices (tests)."""
    global _probe
    _probe = probe or installer.smoke_test
    _probe_cache.clear()


def probe_devices(settings: Settings, name: str) -> list[str]:
    """Ask the env's host which devices it can use (`hello`); cached for 60 s, falls back to the install record."""
    now = time.monotonic()
    cached = _probe_cache.get(name)
    if cached and now - cached[0] < _PROBE_TTL_S:
        return cached[1]
    marker = read_marker(settings, name) or {}
    devices: list[str] = list(marker.get("devices", ["cpu"]))
    with contextlib.suppress(Exception):  # a broken host must not break /system/info
        devices = list(_probe(settings, name).get("devices", devices))
    _probe_cache[name] = (now, devices)
    return devices


class RuntimesAdapter:
    """`RuntimesPort`: install state and available devices of every env, for `/system/info`."""

    def statuses(self, settings: Settings, engine: Engine) -> dict[str, dict[str, Any]]:
        """Return `{runtime: {"installed", "providers"}}`."""
        result: dict[str, dict[str, Any]] = {}
        for name in RUNTIME_NAMES:
            ready = is_ready(settings, engine, name)
            result[name] = {"installed": ready, "providers": probe_devices(settings, name) if ready else None}
        return result
