"""`/api/v1/health`, `/system/info` and `/settings` with psutil and GPU detection mocked."""

from __future__ import annotations

from collections import namedtuple
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.db import get_engine
from app.core.timeutil import utcnow
from app.services.system import repository, service
from app.services.system.controller import WORKER_HEARTBEAT_KEY


def test_health_reports_db_and_worker(api: TestClient, settings: Settings) -> None:
    """Without a heartbeat the worker is `down`; a fresh heartbeat makes it `alive`."""
    first = api.get("/api/v1/health").json()
    assert first == {"status": "ok", "version": "0.2.0", "db": "ok", "worker": "down"}
    repository.set_value(get_engine(settings), WORKER_HEARTBEAT_KEY, utcnow().isoformat())
    assert api.get("/api/v1/health").json()["worker"] == "alive"
    repository.set_value(get_engine(settings), WORKER_HEARTBEAT_KEY, "2020-01-01T00:00:00+00:00")
    assert api.get("/api/v1/health").json()["worker"] == "down"


def test_legacy_health_is_unchanged(api: TestClient) -> None:
    """The v0.1 `/health` keeps its minimal body."""
    assert api.get("/health").json() == {"status": "ok"}


def test_system_info_with_mocked_machine(api: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU, RAM and GPU values come from psutil/GPU detection; runtimes are not installed yet."""
    memory = namedtuple("memory", "total available")
    monkeypatch.setattr(service.psutil, "virtual_memory", lambda: memory(32 * 1024**3, 16 * 1024**3))
    monkeypatch.setattr(service.psutil, "cpu_count", lambda logical=True: 10)
    monkeypatch.setattr(
        service, "detect_gpus", lambda force=False: [service.GpuInfo(vendor="nvidia", name="RTX", memory_mb=8192)]
    )
    monkeypatch.setattr(service.sys, "platform", "linux")
    info = api.get("/api/v1/system/info").json()
    assert (info["cpu_cores"], info["ram_total_mb"], info["ram_free_mb"]) == (10, 32768, 16384)
    assert info["gpus"] == [{"vendor": "nvidia", "name": "RTX", "memory_mb": 8192}]
    assert info["accelerators"] == ["cpu", "cuda"]
    assert info["runtimes"]["rt-onnx"] == {"installed": False, "providers": None}


def test_apple_silicon_accelerators(monkeypatch: pytest.MonkeyPatch) -> None:
    """Apple Silicon offers mps and coreml next to cpu (D9)."""
    monkeypatch.setattr(service.sys, "platform", "darwin")
    monkeypatch.setattr(service.platform, "machine", lambda: "arm64")
    assert service.accelerators([]) == ["cpu", "mps", "coreml"]


def test_settings_get_patch_and_validation(api: TestClient, tmp_path: Path) -> None:
    """Patched values persist; an unwritable models folder is `400 dir_not_writable`."""
    before = api.get("/api/v1/settings").json()
    assert before["max_pipeline_workers"] == 1 and before["default_device"] == "auto"
    target = tmp_path / "models-elsewhere"
    after = api.patch(
        "/api/v1/settings", json={"models_dir": str(target), "max_pipeline_workers": 2, "keep_intermediates": True}
    )
    assert after.status_code == 200
    assert after.json() == {
        "models_dir": str(target),
        "max_pipeline_workers": 2,
        "default_device": "auto",
        "keep_intermediates": True,
    }
    assert target.is_dir() and api.get("/api/v1/settings").json()["max_pipeline_workers"] == 2

    blocker = tmp_path / "file"
    blocker.write_text("x")
    bad = api.patch("/api/v1/settings", json={"models_dir": str(blocker / "sub")})
    assert (bad.status_code, bad.json()["error"]["code"]) == (400, "dir_not_writable")
    invalid = api.patch("/api/v1/settings", json={"default_device": "tpu"})
    assert invalid.status_code == 422
