"""WR-03: host client against real host subprocesses: lifecycle, crash restart, timeouts, pool reuse and registry."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from app.core.config import Settings
from app.services.models.runtimes import hosts
from app.services.models.runtimes.host_client import (
    HostCrashed,
    HostError,
    HostTimeout,
    Launch,
    RuntimeHostClient,
)
from app.services.models.runtimes.launcher import launch_for

BACKEND = Path(__file__).resolve().parents[1]
LAUNCH = Launch([sys.executable, "-m", "runtimes.host"], BACKEND, {"AF_RUNTIME_NAME": "rt-test"})


def image(path: Path) -> str:
    """Write a small image and return its path as text."""
    cv2.imwrite(str(path), np.random.default_rng(0).integers(0, 255, (40, 80, 3), dtype=np.uint8))
    return str(path)


def spec(model: Path, classes: list[str] | None = None) -> dict[str, Any]:
    """A dummy-format spec payload."""
    return {"format": "dummy", "path": str(model), "classes": classes or ["thing"]}


def test_client_lifecycle_and_logs(tmp_path: Path) -> None:
    logs: list[str] = []
    client = RuntimeHostClient(LAUNCH, on_log=logs.append)
    hello = client.start()
    assert hello["runtime"] == "rt-test" and client.alive and client.pid
    info = client.load(spec(tmp_path / "m.bin", ["car"]), "cpu")
    assert info["classes"] == ["car"]
    reply = client.predict(image(tmp_path / "a.png"), {"conf": 0.3})
    assert reply["detections"][0]["name"] == "car" and (reply["width"], reply["height"]) == (80, 40)
    client.stop()
    assert not client.alive
    assert any("loaded dummy model" in line for line in logs)


def test_predict_error_is_reported_and_host_keeps_running(tmp_path: Path) -> None:
    client = RuntimeHostClient(LAUNCH)
    client.start()
    client.load(spec(tmp_path / "boom.bin"), "cpu")
    with pytest.raises(HostError) as caught:
        client.predict(image(tmp_path / "a.png"), {})
    assert caught.value.code == "predict_failed" and "boom" in caught.value.message
    assert client.alive
    client.stop()


def test_host_crash_restarts_once_and_retries(tmp_path: Path) -> None:
    client = RuntimeHostClient(LAUNCH)
    client.start()
    client.load(spec(tmp_path / "crashonce.bin"), "cpu")
    first_pid = client.pid
    reply = client.predict(image(tmp_path / "a.png"), {})  # the first call kills the host; the retry succeeds
    assert reply["ok"] and client.restarts == 1 and client.pid != first_pid
    client.stop()


def test_second_crash_fails(tmp_path: Path) -> None:
    client = RuntimeHostClient(LAUNCH)
    client.start()
    client.load(spec(tmp_path / "crash.bin"), "cpu")
    with pytest.raises(HostCrashed):
        client.predict(image(tmp_path / "a.png"), {})
    assert client.restarts == 1
    with pytest.raises(HostCrashed):
        client.predict(image(tmp_path / "a.png"), {})
    client.stop()


def test_timeout_kills_the_host(tmp_path: Path) -> None:
    client = RuntimeHostClient(LAUNCH, timeouts={"predict": 1.0})
    client.start()
    client.load(spec(tmp_path / "hang.bin"), "cpu")
    started = time.monotonic()
    with pytest.raises(HostTimeout) as caught:
        client.predict(image(tmp_path / "a.png"), {})
    assert time.monotonic() - started < 20 and caught.value.code == "host_timeout"
    assert not client.alive
    client.stop()


def test_hosts_are_started_offline_with_a_private_config(settings: Settings) -> None:
    env = launch_for(settings, "rt-torch").env
    assert env["YOLO_OFFLINE"] == "1" and env["YOLO_AUTOINSTALL"] == "False"
    assert Path(env["YOLO_CONFIG_DIR"]).is_relative_to(settings.home)


def test_bad_command_is_reported_as_a_crash() -> None:
    client = RuntimeHostClient(Launch([sys.executable, "-c", "import sys; sys.exit(2)"]), timeouts={"hello": 5.0})
    with pytest.raises(HostCrashed):
        client.start()


def test_pool_reuses_hosts_and_stops_idle_ones(settings: Settings, local_hosts: None, tmp_path: Path) -> None:
    pool = hosts.HostPool(idle_timeout_s=0.2)
    payload = spec(tmp_path / "m.bin")
    first = pool.acquire(settings, "rt-test", "mdl_1", payload, "cpu")
    second = pool.acquire(settings, "rt-test", "mdl_1", payload, "cpu")
    assert first is second and first.leases == 2
    other = pool.acquire(settings, "rt-test", "mdl_1", spec(tmp_path / "m.bin", ["x", "y"]), "cpu")
    assert other is not first  # a changed spec never reuses an old host

    listed = {item["host_id"]: item for item in hosts.list_hosts(settings)}
    assert {first.host_id, other.host_id} <= set(listed) and listed[first.host_id]["model_id"] == "mdl_1"

    first.client.restarts = 1
    assert pool.acquire(settings, "rt-test", "mdl_1", payload, "cpu").client.restarts == 0
    pool.release(first)
    pool.release(first)
    pool.release(second)
    pool.release(other)
    reaped = pool.reap_idle(settings, now=time.monotonic() + 1)
    assert set(reaped) == {first.host_id, other.host_id}
    assert not first.client.alive
    assert hosts.list_hosts(settings) == []


def test_stop_host_by_id_and_unknown_ids(settings: Settings, local_hosts: None, tmp_path: Path) -> None:
    entry = hosts.get_pool(settings).acquire(settings, "rt-test", "mdl_2", spec(tmp_path / "m.bin"), "cpu")
    assert hosts.stop_host(settings, entry.host_id) is True
    assert not entry.client.alive and hosts.list_hosts(settings) == []
    assert hosts.stop_host(settings, "h_missing") is False


def test_registry_entries_of_dead_processes_are_dropped(settings: Settings) -> None:
    folder = settings.home / "runtimes" / "hosts"
    folder.mkdir(parents=True)
    (folder / "h_dead.json").write_text(
        '{"host_id": "h_dead", "runtime": "rt-onnx", "model_id": "mdl_x", "pid": 999999, "device": "cpu"}'
    )
    assert hosts.list_hosts(settings) == []
    assert not (folder / "h_dead.json").exists()
