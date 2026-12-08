"""WR-04, WR-16: runtime env manager and routes, with a fake `uv` runner so no env is really installed."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.db import get_engine
from app.services.models.runtimes import controller, paths, repository

HELLO = {
    "protocol": 1,
    "python": "3.12.4",
    "packages": {"onnxruntime": "1.0", "numpy": "2.0"},
    "devices": ["cpu", "coreml"],
}


class FakeUv:
    """Records commands and creates the files a real `uv venv` would."""

    def __init__(self, fail_on: str | None = None) -> None:
        self.commands: list[list[str]] = []
        self.fail_on = fail_on

    def __call__(self, command: list[str], on_line: Callable[[str], None]) -> int:
        self.commands.append(command)
        on_line("fake uv: " + " ".join(command[1:3]))
        if self.fail_on and self.fail_on in command:
            return 1
        if command[1:2] == ["venv"]:
            python = paths.venv_python(self.settings, self.runtime)
            python.parent.mkdir(parents=True, exist_ok=True)
            python.write_text("")
        return 0

    settings: Settings
    runtime = "rt-onnx"


@pytest.fixture
def uv(settings: Settings) -> Iterator[FakeUv]:
    """Install hooks with a fake runner and a fake smoke test; executor runs the work inline."""
    fake = FakeUv()
    fake.settings = settings
    controller.set_install_executor(lambda work: work())
    controller.set_install_hooks(runner=fake, smoke=lambda _s, _n: dict(HELLO))
    yield fake
    controller.set_install_executor(None)
    controller.set_install_hooks()


def events_of(api: TestClient, url: str) -> list[tuple[str, dict[str, Any]]]:
    """Read a finished SSE stream into `(event, data)` pairs."""
    body = api.get(url).text
    found: list[tuple[str, dict[str, Any]]] = []
    for block in body.split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in lines and lines["event"] != "end":
            found.append((lines["event"], json.loads(lines.get("data", "{}"))))
    return found


def test_list_reports_four_missing_envs_with_size_estimates(api: TestClient) -> None:
    items = {item["name"]: item for item in api.get("/api/v1/runtimes").json()["items"]}
    assert set(items) == {"rt-onnx", "rt-torch", "rt-tf", "rt-transformers"}
    assert all(item["status"] == "missing" and item["install_size_estimate_mb"] for item in items.values())
    assert items["rt-onnx"]["formats"] == ["onnx"]


def test_install_runs_the_steps_and_marks_ready(api: TestClient, settings: Settings, uv: FakeUv) -> None:
    reply = api.post("/api/v1/runtimes/rt-onnx/install", json={"accelerator": "cpu"})
    assert reply.status_code == 202
    body = reply.json()
    assert body["job_id"].startswith("rt_") and body["events_url"].endswith(f"{body['job_id']}/events")

    verbs = [command[1:3] for command in uv.commands]
    assert verbs[0] == ["python", "install"] and verbs[1][0] == "venv" and ["pip", "install"] in verbs
    assert any("requirements-" in part for command in uv.commands for part in command)

    item = next(i for i in api.get("/api/v1/runtimes").json()["items"] if i["name"] == "rt-onnx")
    assert item["status"] == "ready" and item["python"] == "3.12.4" and "coreml" in item["devices"]
    assert item["packages"]["onnxruntime"] == "1.0" and item["install_size_estimate_mb"] is None
    assert (paths.code_dir(settings, "rt-onnx") / "runtimes" / "host.py").is_file()
    assert not list((paths.code_dir(settings, "rt-onnx") / "runtimes").glob("rt-*"))

    events = events_of(api, body["events_url"])
    statuses = [data["status"] for name, data in events if name == "job_status"]
    assert statuses == ["running", "completed"]
    stages = [data["stage"] for name, data in events if name == "stage_started"]
    assert stages == ["python", "venv", "packages", "code", "smoke"]
    assert any(name == "log" and data["tag"] == "#runtime" for name, data in events)


def test_failed_install_reports_error_and_cleans_up(api: TestClient, settings: Settings, uv: FakeUv) -> None:
    uv.fail_on = "-r"
    body = api.post("/api/v1/runtimes/rt-onnx/install", json={"accelerator": "cpu"}).json()
    item = next(i for i in api.get("/api/v1/runtimes").json()["items"] if i["name"] == "rt-onnx")
    assert item["status"] == "broken" and "packages failed" in item["error"]
    assert not paths.env_dir(settings, "rt-onnx").exists()
    events = events_of(api, body["events_url"])
    assert events[-1][0] == "job_status" and events[-1][1]["status"] == "failed"
    uv.fail_on = None
    assert api.post("/api/v1/runtimes/rt-onnx/install", json={"accelerator": "cpu"}).status_code == 202
    assert next(i for i in api.get("/api/v1/runtimes").json()["items"] if i["name"] == "rt-onnx")["status"] == "ready"


def test_missing_packages_after_smoke_fail_the_install(api: TestClient, uv: FakeUv) -> None:
    controller.set_install_hooks(runner=uv, smoke=lambda _s, _n: {**HELLO, "packages": {"numpy": "2.0"}})
    api.post("/api/v1/runtimes/rt-onnx/install", json={})
    item = next(i for i in api.get("/api/v1/runtimes").json()["items"] if i["name"] == "rt-onnx")
    assert item["status"] == "broken" and "onnxruntime or onnxruntime-gpu" in item["error"]


def test_torch_comes_from_its_own_index_on_cuda_hosts(
    api: TestClient, uv: FakeUv, monkeypatch: pytest.MonkeyPatch
) -> None:
    uv.runtime = "rt-torch"
    monkeypatch.setattr(paths.sys, "platform", "linux")
    monkeypatch.setattr(paths.platform, "machine", lambda: "x86_64")
    controller.set_install_hooks(runner=uv, smoke=lambda _s, _n: {**HELLO, "packages": {"torch": "2.5"}})
    api.post("/api/v1/runtimes/rt-torch/install", json={"accelerator": "cuda"})
    torch_call = next(c for c in uv.commands if "--index-url" in c)
    assert torch_call[torch_call.index("--index-url") + 1].endswith("/cu128") and "torch" in torch_call
    assert any("requirements-linux-cuda.txt" in part for c in uv.commands for part in c)


def test_second_install_is_rejected_while_one_runs(api: TestClient, uv: FakeUv) -> None:
    pending: list[Callable[[], None]] = []
    controller.set_install_executor(pending.append)
    first = api.post("/api/v1/runtimes/rt-onnx/install", json={"accelerator": "cpu"})
    assert first.status_code == 202
    again = api.post("/api/v1/runtimes/rt-onnx/install", json={"accelerator": "cpu"})
    assert again.status_code == 409 and again.json()["error"]["code"] == "runtime_installing"
    assert (
        next(i for i in api.get("/api/v1/runtimes").json()["items"] if i["name"] == "rt-onnx")["status"] == "installing"
    )
    assert api.delete("/api/v1/runtimes/rt-onnx").json()["error"]["code"] == "runtime_in_use"
    pending[0]()
    assert api.get("/api/v1/runtimes").json()["items"][0]["status"] in {"ready", "missing"}


def test_unknown_runtime_and_unknown_install(api: TestClient) -> None:
    assert api.post("/api/v1/runtimes/rt-nope/install", json={}).json()["error"]["code"] == "runtime_unknown"
    assert api.delete("/api/v1/runtimes/rt-nope").status_code == 404
    assert api.get("/api/v1/runtimes/installs/rt_missing/events").json()["error"]["code"] == "install_not_found"


def test_disk_full_is_507(api: TestClient, uv: FakeUv, monkeypatch: pytest.MonkeyPatch) -> None:
    class Usage:
        free = 1024

    monkeypatch.setattr(controller.shutil, "disk_usage", lambda _p: Usage())
    reply = api.post("/api/v1/runtimes/rt-torch/install", json={"accelerator": "cpu"})
    assert reply.status_code == 507 and reply.json()["error"]["code"] == "disk_full"


def test_delete_removes_the_env(api: TestClient, settings: Settings, uv: FakeUv) -> None:
    api.post("/api/v1/runtimes/rt-onnx/install", json={"accelerator": "cpu"})
    assert api.delete("/api/v1/runtimes/rt-onnx").status_code == 204
    assert not paths.env_dir(settings, "rt-onnx").exists()
    assert api.get("/api/v1/runtimes").json()["items"][0]["status"] == "missing"


def test_interrupted_install_is_reported_broken(api: TestClient, settings: Settings) -> None:
    repository.start_install(get_engine(settings), "rt-tf", "rt_old", "cpu")
    item = next(i for i in api.get("/api/v1/runtimes").json()["items"] if i["name"] == "rt-tf")
    assert item["status"] == "broken" and "interrupted" in item["error"]


def test_protocol_change_marks_env_broken(api: TestClient, settings: Settings, uv: FakeUv) -> None:
    api.post("/api/v1/runtimes/rt-onnx/install", json={"accelerator": "cpu"})
    marker = paths.ready_marker(settings, "rt-onnx")
    data = json.loads(marker.read_text())
    marker.write_text(json.dumps({**data, "protocol": 99}))
    item = next(i for i in api.get("/api/v1/runtimes").json()["items"] if i["name"] == "rt-onnx")
    assert item["status"] == "broken" and "protocol" in item["error"]


def test_platform_keys() -> None:
    assert paths.platform_key(False, "darwin", "arm64") == "macos-arm64"
    assert paths.platform_key(False, "darwin", "x86_64") is None
    assert paths.platform_key(True, "linux", "x86_64") == "linux-cuda"
    assert paths.platform_key(False, "win32", "AMD64") == "windows-cpu"
    assert paths.platform_key(False, "freebsd", "x86_64") is None


def test_every_requirements_file_exists() -> None:
    for name in ("rt-onnx", "rt-torch", "rt-tf", "rt-transformers"):
        for key in ("macos-arm64", "linux-cpu", "linux-cuda", "windows-cpu", "windows-cuda"):
            assert paths.requirements_file(name, key).is_file(), (name, key)
    assert paths.manifest()["protocol"] == controller.paths.PROTOCOL_VERSION


def test_system_info_asks_installed_hosts_for_devices(api: TestClient, uv: FakeUv) -> None:
    asked: list[str] = []

    def probe(_settings: Settings, name: str) -> dict[str, Any]:
        asked.append(name)
        return {"devices": ["cpu", "mps"]}

    controller.set_probe(probe)
    try:
        assert api.get("/api/v1/system/info").json()["runtimes"]["rt-onnx"] == {"installed": False, "providers": None}
        api.post("/api/v1/runtimes/rt-onnx/install", json={"accelerator": "cpu"})
        runtimes = api.get("/api/v1/system/info").json()["runtimes"]
        assert runtimes["rt-onnx"] == {"installed": True, "providers": ["cpu", "mps"]}
        assert runtimes["rt-torch"]["installed"] is False
        api.get("/api/v1/system/info")
        assert asked == ["rt-onnx"]  # the second call is served from the 60 second cache
    finally:
        controller.set_probe(None)


def test_protocol_constants_match_the_runtime_side() -> None:
    from app.services.models.runtimes import host_client
    from runtimes import protocol

    assert host_client.PROTOCOL_VERSION == protocol.PROTOCOL_VERSION == paths.PROTOCOL_VERSION
