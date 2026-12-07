"""`/api/v1/sources/roboflow` routes with a fake workflow client."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.services.models.sources.roboflow import controller
from tests.support import FakeClient, bus_result


class StatusError(Exception):
    """Exception carrying an HTTP status, like the SDK's call errors."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"http {status_code}")
        self.status_code = status_code


class FailingClient:
    """Client that raises the given exception."""

    def __init__(self, error: Exception) -> None:
        self.error = error

    def run_image(self, image_path: Any) -> Any:
        """Raise."""
        raise self.error


def test_config_has_no_key(api: TestClient, settings: Settings) -> None:
    """The config endpoint reports `api_key_set` but never the key."""
    settings.roboflow_workspace_name, settings.roboflow_workflow_id = "rod", "stair-detect"
    response = api.get("/api/v1/sources/roboflow/config")
    assert response.json() == {
        "api_url": "https://serverless.roboflow.com",
        "api_key_set": True,
        "workspace_name": "rod",
        "workflow_id": "stair-detect",
        "use_cache": True,
        "confidence": 0.4,
    }
    assert "env-key" not in response.text


def test_connection_ok(api: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """A working workflow returns latency and the classes it saw; the key is not echoed."""
    seen: list[Any] = []

    def factory(config: Any) -> Any:
        seen.append(config)
        return FakeClient(bus_result())

    monkeypatch.setattr(controller, "_default_client", factory)
    response = api.post("/api/v1/sources/roboflow/test", json={"api_key": "typed-key-123456", "workflow_id": "wf"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True and payload["classes_seen"] == ["bus"] and payload["latency_ms"] >= 0
    assert "typed-key-123456" not in response.text
    assert seen[0].workflow_id == "wf" and seen[0].api_key.get_secret_value() == "typed-key-123456"


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (StatusError(401), 401, "roboflow_unauthorized"),
        (StatusError(403), 401, "roboflow_unauthorized"),
        (StatusError(404), 404, "roboflow_workflow_not_found"),
        (ConnectionError("down"), 502, "roboflow_unreachable"),
    ],
)
def test_error_mapping(
    api: TestClient, monkeypatch: pytest.MonkeyPatch, error: Exception, status: int, code: str
) -> None:
    """SDK failures map to 401, 404 and 502 codes."""
    monkeypatch.setattr(controller, "_default_client", lambda config: FailingClient(error))
    response = api.post("/api/v1/sources/roboflow/test", json={})
    assert (response.status_code, response.json()["error"]["code"]) == (status, code)


def test_missing_key(api: TestClient, settings: Settings) -> None:
    """No key anywhere is `400 roboflow_key_missing`."""
    settings.roboflow_api_key = ""
    response = api.post("/api/v1/sources/roboflow/test", json={})
    assert (response.status_code, response.json()["error"]["code"]) == (400, "roboflow_key_missing")
