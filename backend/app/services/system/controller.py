"""Use cases of the system endpoints: health, system info and persisted settings."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from sqlalchemy import Engine, text

from app import __version__
from app.core.config import Settings
from app.core.errors import ApiError
from app.core.ports import runtimes_port
from app.core.timeutil import utcnow
from app.services.system import repository, service
from app.services.system.schemas import HealthOut, RuntimeStatus, SettingsOut, SettingsPatch, SystemInfoOut

WORKER_HEARTBEAT_KEY = "worker_heartbeat"
WORKER_ALIVE_WITHIN_S = 30
RUNTIME_NAMES = ("rt-onnx", "rt-torch", "rt-tf", "rt-transformers")


def health(engine: Engine, settings: Settings) -> HealthOut:
    """`GET /health`: database reachability and worker liveness."""
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        db = "ok"
    except Exception:
        db = "error"
    alive = settings.inline_worker
    beat = repository.get_value(engine, WORKER_HEARTBEAT_KEY) if db == "ok" else None
    if beat:
        stamp = datetime.fromisoformat(beat)
        alive = alive or utcnow() - stamp < timedelta(seconds=WORKER_ALIVE_WITHIN_S)
    return HealthOut(version=__version__, db=db, worker="alive" if alive else "down")


def system_info(engine: Engine, settings: Settings) -> SystemInfoOut:
    """`GET /system/info`: machine facts plus the install state and devices of each runtime env."""
    gpus = service.detect_gpus()
    return SystemInfoOut(
        **service.machine_facts(),
        gpus=gpus,
        accelerators=service.accelerators(gpus),
        runtimes={
            name: RuntimeStatus(**state)
            for name, state in runtimes_port().statuses(settings, engine).items()
            if name in RUNTIME_NAMES
        },
    )


def effective_settings(engine: Engine, settings: Settings) -> SettingsOut:
    """Return the settings in force: stored values over `.env` defaults."""
    stored = repository.get_all(engine)
    return SettingsOut(
        models_dir=str(stored.get("models_dir") or settings.effective_models_dir),
        max_pipeline_workers=int(stored.get("max_pipeline_workers") or settings.max_pipeline_workers),
        default_device=str(stored.get("default_device") or settings.default_device),
        keep_intermediates=bool(stored.get("keep_intermediates", settings.keep_intermediates)),
    )


def patch_settings(engine: Engine, settings: Settings, patch: SettingsPatch) -> SettingsOut:
    """`PATCH /settings`: validate and persist the given fields.

    Raises:
        ApiError: `400 dir_not_writable` when the models folder cannot be created or written.
    """
    changes = patch.model_dump(exclude_none=True)
    if "models_dir" in changes:
        folder = Path(changes["models_dir"]).expanduser()
        try:
            folder.mkdir(parents=True, exist_ok=True)
            probe = folder / ".write-test"
            probe.write_text("ok")
            probe.unlink()
        except OSError as error:
            raise ApiError("dir_not_writable", f"Cannot write to '{folder}'.", 400, {"path": str(folder)}) from error
        changes["models_dir"] = str(folder)
    for key, value in changes.items():
        repository.set_value(engine, key, value)
    return effective_settings(engine, settings)
