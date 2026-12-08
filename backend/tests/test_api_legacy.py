"""v0.1 routes (`/jobs`, `/jobs/{id}`, `/jobs/{id}/logs`, `/jobs/{id}/dataset`) running on the v0.2 job service.

Compared with v0.1 the only deliberate change is the test setup: jobs now run in a
worker, so the tests enable the in-process `inline_worker` and inject a fake detector.
"""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import Settings, get_settings
from app.core.secrets import vault
from app.legacy.routes import get_detector_factory
from app.main import app
from app.pipeline.stage import JobContext
from app.services.models.sources.roboflow.detector import RoboflowDetector
from app.shared.types import Detector
from tests.support import FakeClient, bus_result

CAPTURED: list[dict[str, Any]] = []


def fake_factory(config: Any, ctx: JobContext) -> Detector:
    """Detector factory override that records what the stage got and returns a canned bus answer."""
    CAPTURED.append({"config": config, "secrets": dict(ctx.secrets)})
    return RoboflowDetector(FakeClient(bus_result(10, 10)))


@pytest.fixture
def legacy(tmp_path: Path) -> Iterator[tuple[TestClient, Settings]]:
    """A client wired to an isolated home with the inline worker and the fake detector."""
    CAPTURED.clear()
    vault.clear()
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        annotationflow_home=tmp_path / "home",
        output_dir=tmp_path / "output",
        upload_dir=tmp_path / "uploads",
        roboflow_api_key="env-key",
        inline_worker=True,
    )
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_detector_factory] = lambda: fake_factory
    try:
        yield TestClient(app), settings
    finally:
        app.dependency_overrides.clear()


def png_bytes(color: str = "yellow") -> bytes:
    """A 10 x 10 PNG."""
    buffer = io.BytesIO()
    Image.new("RGB", (10, 10), color).save(buffer, "PNG")
    return buffer.getvalue()


def upload(client: TestClient, config: dict[str, Any] | None = None) -> Any:
    """POST one `bus.png` the way the v0.1 frontend does."""
    data = {"config": json.dumps(config)} if config else {}
    return client.post("/jobs", data=data, files=[("files", ("bus.png", png_bytes(), "image/png"))])


def test_create_job_rejects_invalid_runtime_ratios(legacy: tuple[TestClient, Settings]) -> None:
    """Invalid split ratios fail before a job is queued, with the v0.1 detail text."""
    client, _ = legacy
    response = upload(client, {"TRAIN_RATIO": 0.9, "VAL_RATIO": 0.2, "TEST_RATIO": 0.1})
    assert response.status_code == 400
    assert response.json()["detail"] == "TRAIN_RATIO + VAL_RATIO + TEST_RATIO must equal 1.0"


def test_missing_key_is_reported_like_v01(legacy: tuple[TestClient, Settings]) -> None:
    """Without a key anywhere the old `500 ROBOFLOW_API_KEY is not configured` is kept."""
    client, settings = legacy
    settings.roboflow_api_key = ""
    response = upload(client)
    assert response.status_code == 500
    assert response.json()["detail"] == "ROBOFLOW_API_KEY is not configured"


def test_create_job_accepts_optional_runtime_config(legacy: tuple[TestClient, Settings]) -> None:
    """Runtime form config overrides settings for one job; the key is never exposed or stored."""
    client, settings = legacy
    config = {
        "ROBOFLOW_API_KEY": "runtime-key-123456",
        "ROBOFLOW_WORKSPACE_NAME": "runtime-workspace",
        "ROBOFLOW_WORKFLOW_ID": "runtime-workflow",
        "ROBOFLOW_USE_CACHE": False,
        "ROBOFLOW_CONFIDENCE": 0.73,
        "TRAIN_RATIO": 1,
        "VAL_RATIO": 0,
        "TEST_RATIO": 0,
    }
    response = upload(client, config)
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "processing" and payload["summary"] == {}

    summary = client.get(f"/jobs/{payload['job_id']}").json()["summary"]
    assert (summary["train_count"], summary["valid_count"], summary["test_count"]) == (1, 0, 0)
    runtime = summary["runtime_config"]
    assert runtime["roboflow_workspace_name"] == "runtime-workspace"
    assert runtime["roboflow_workflow_id"] == "runtime-workflow"
    assert runtime["roboflow_use_cache"] is False
    assert runtime["roboflow_confidence"] == 0.73
    assert "roboflow_api_key" not in runtime
    assert CAPTURED[0]["secrets"] == {"roboflow_api_key": "runtime-key-123456"}

    # RF-05: the key is nowhere on disk (database, WAL, job folder, imports).
    for path in settings.home.rglob("*"):
        if path.is_file():
            assert b"runtime-key-123456" not in path.read_bytes(), path


def test_create_job_processes_upload_and_returns_logs(legacy: tuple[TestClient, Settings]) -> None:
    """Uploading an image creates a processed job with readable logs and a dataset ZIP."""
    client, _ = legacy
    response = upload(client)
    assert response.status_code == 200
    job_id = response.json()["job_id"]

    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "completed"
    assert job["summary"]["classes"] == ["bus"]

    logs = client.get(f"/jobs/{job_id}/logs").json()["logs"]
    messages = [log["message"] for log in logs]
    assert messages[0] == "Job started"
    assert {"Normalized image to JPG", "Wrote YOLO labels", "Job completed"} <= set(messages)

    dataset = client.get(f"/jobs/{job_id}/dataset")
    assert dataset.status_code == 200
    with zipfile.ZipFile(io.BytesIO(dataset.content)) as archive:
        assert "dataset/data.yaml" in archive.namelist()
        assert "dataset/train/labels/bus.txt" in archive.namelist()


def test_unknown_job_is_404_with_detail(legacy: tuple[TestClient, Settings]) -> None:
    """Unknown ids answer `{detail: ...}` on every legacy route."""
    client, _ = legacy
    for suffix in ("", "/logs", "/dataset"):
        response = client.get(f"/jobs/nope{suffix}")
        assert response.status_code == 404
        assert response.json()["detail"] in ("Job not found", "Dataset not found")


def test_v01_job_folders_are_still_readable(legacy: tuple[TestClient, Settings]) -> None:
    """Jobs written by v0.1 under `output/jobs/<id>` keep working for polling and download."""
    client, settings = legacy
    old = settings.output_dir / "jobs" / "abc123"
    (old / "dataset").mkdir(parents=True)
    (old / "dataset" / "data.yaml").write_text("nc: 1\n")
    (old / "summary.json").write_text(json.dumps({"processed_images": 2}))
    (old / "logs.jsonl").write_text(json.dumps({"level": "info", "message": "Job completed"}) + "\n")
    assert client.get("/jobs/abc123").json() == {
        "job_id": "abc123",
        "status": "completed",
        "summary": {"processed_images": 2},
    }
    assert client.get("/jobs/abc123/logs").json()["logs"][0]["message"] == "Job completed"
    assert client.get("/jobs/abc123/dataset").status_code == 200


def test_cors_allows_frontend_origins() -> None:
    """Browser requests from the Vite origins get CORS headers on the legacy upload route."""
    client = TestClient(app)
    for origin in ("http://localhost:8081", "http://127.0.0.1:8081"):
        response = client.options("/jobs", headers={"Origin": origin, "Access-Control-Request-Method": "POST"})
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == origin
