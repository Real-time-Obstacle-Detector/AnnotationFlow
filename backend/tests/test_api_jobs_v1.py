"""`/api/v1/jobs` routes: plan, enqueue, read, list, cancel, retry, delete and their error codes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.db import get_engine
from app.services.jobs import repository
from app.worker.pipeline_worker import PipelineWorker
from tests.support import FakeClient, create_import, make_definition

STAGES = make_definition(ratios=(0.8, 0.1, 0.1)).model_dump(mode="json")["stages"]


BAD_SPLIT = [
    {**stage, "config": {"train": 0.5, "val": 0.1, "test": 0.1}} if stage["name"] == "split" else stage
    for stage in STAGES
]


def body(import_id: str | None, stages: list[dict[str, Any]] | None = None, **extra: Any) -> dict[str, Any]:
    """A request body for plan/create."""
    payload: dict[str, Any] = {"stages": stages if stages is not None else STAGES, **extra}
    if import_id:
        payload["source"] = {"import_id": import_id}
    return payload


@pytest.fixture
def import_id(settings: Settings, api: TestClient) -> str:
    """An import with three images."""
    return create_import(settings, ["a.png", "b.png", "c.png"])


def test_plan_returns_estimate_without_side_effects(api: TestClient, import_id: str) -> None:
    """Plan lists every stage (import first), image counts, estimates and the Roboflow upload warning."""
    response = api.post("/api/v1/jobs/plan", json=body(import_id))
    assert response.status_code == 200
    plan = response.json()
    assert plan["valid"] is True and plan["images_in"] == 3 and plan["images_out"] == 3
    assert [stage["name"] for stage in plan["stages"]] == ["import", "validate", "detect", "split", "export"]
    assert plan["est_seconds"] > 0
    assert [w["code"] for w in plan["warnings"]] == ["dedupe_unknown", "roboflow_upload"]
    assert api.get("/api/v1/jobs").json()["total"] == 0


@pytest.mark.parametrize(
    ("payload", "status", "code"),
    [
        ({"stages": [{"name": "split"}, {"name": "detect"}]}, 422, "invalid_stage_order"),
        ({"stages": [{"name": "teleport"}]}, 422, "unknown_stage"),
        ({"stages": [{"name": "validate"}]}, 422, "missing_stage"),
        ({"stages": BAD_SPLIT}, 422, "invalid_stage_config"),
        ({"source": {"import_id": "imp_missing"}, "stages": STAGES}, 404, "import_not_found"),
        ({"stages": [{"name": "detect", "config": {"model_ref": "catalog:rod-yolo26n"}}]}, 409, "model_not_ready"),
        ({"stages": "nope"}, 422, "validation_error"),
    ],
)
def test_plan_error_codes(api: TestClient, payload: dict[str, Any], status: int, code: str) -> None:
    """Every documented plan error has its status and code."""
    response = api.post("/api/v1/jobs/plan", json=payload)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code


def test_create_get_list_and_secret_handling(api: TestClient, settings: Settings, import_id: str) -> None:
    """POST /jobs queues a job; the run-time key is replaced by `runtime` and never returned."""
    stages = [dict(stage) for stage in STAGES]
    stages[1] = {"name": "detect", "config": {"roboflow": {"api_key": "super-secret-key-1", "workflow_id": "wf"}}}
    response = api.post("/api/v1/jobs", json=body(import_id, stages))
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    assert job_id.startswith("job_") and response.json()["status"] == "queued"

    job = api.get(f"/api/v1/jobs/{job_id}").json()
    assert job["status"] == "queued" and job["plan"]["images_in"] == 3
    detect = next(stage for stage in job["definition"]["stages"] if stage["name"] == "detect")
    assert detect["config"]["roboflow"] == {"api_key": "runtime", "workflow_id": "wf"}
    assert "super-secret-key-1" not in api.get(f"/api/v1/jobs/{job_id}").text

    page = api.get("/api/v1/jobs?page=1&page_size=10").json()
    assert (page["total"], page["total_pages"], [item["id"] for item in page["items"]]) == (1, 1, [job_id])
    assert api.get("/api/v1/jobs?status=running").json()["total"] == 0


def test_top_level_roboflow_block_is_also_moved_to_secrets(api: TestClient, import_id: str) -> None:
    """The `roboflow` block next to the definition behaves like the detect-stage block."""
    response = api.post("/api/v1/jobs", json=body(import_id, roboflow={"api_key": "top-level-key-1"}))
    job = api.get(f"/api/v1/jobs/{response.json()['job_id']}").json()
    assert "top-level-key-1" not in str(job)
    detect = next(stage for stage in job["definition"]["stages"] if stage["name"] == "detect")
    assert detect["config"]["roboflow"]["api_key"] == "runtime"


def test_create_errors(api: TestClient, settings: Settings, import_id: str) -> None:
    """Missing source, missing key and the guard header all answer with the documented codes."""
    assert api.post("/api/v1/jobs", json=body(None)).json()["error"]["code"] == "source_required"
    settings.roboflow_api_key = ""
    missing = api.post("/api/v1/jobs", json=body(import_id))
    assert (missing.status_code, missing.json()["error"]["code"]) == (400, "roboflow_key_missing")
    unguarded = TestClient(api.app).post("/api/v1/jobs", json=body(import_id))
    assert (unguarded.status_code, unguarded.json()["error"]["code"]) == (403, "missing_client_header")


def test_unknown_job_is_404(api: TestClient) -> None:
    """Reads, cancel, retry, delete and events of an unknown id are `404 job_not_found`."""
    for method, path in [
        ("get", "/api/v1/jobs/job_x"),
        ("post", "/api/v1/jobs/job_x/cancel"),
        ("post", "/api/v1/jobs/job_x/retry"),
        ("delete", "/api/v1/jobs/job_x"),
        ("get", "/api/v1/jobs/job_x/events"),
    ]:
        response = getattr(api, method)(path)
        assert (response.status_code, response.json()["error"]["code"]) == (404, "job_not_found"), path


def test_cancel_retry_delete_lifecycle(api: TestClient, settings: Settings, import_id: str) -> None:
    """Queued cancel is immediate; retry only for finished jobs; delete removes the folder."""
    first = api.post("/api/v1/jobs", json=body(import_id)).json()["job_id"]
    assert api.post(f"/api/v1/jobs/{first}/retry").status_code == 409
    cancelled = api.post(f"/api/v1/jobs/{first}/cancel")
    assert (cancelled.status_code, cancelled.json()) == (202, {"status": "cancelled"})
    again = api.post(f"/api/v1/jobs/{first}/cancel")
    assert (again.status_code, again.json()["error"]["code"]) == (409, "job_not_running")

    retried = api.post(f"/api/v1/jobs/{first}/retry")
    assert retried.status_code == 202
    second = retried.json()["job_id"]
    assert second != first and api.get(f"/api/v1/jobs/{second}").json()["retry_of"] == first

    # run the retried job so it has a folder, then delete it
    engine = get_engine(settings)
    PipelineWorker(settings, worker_id="t", engine=engine, detector_factory=lambda *_: _detector()).run_once()
    assert api.get(f"/api/v1/jobs/{second}").json()["status"] == "completed"
    folder = Path(settings.jobs_dir / second)
    assert folder.is_dir()
    assert api.delete(f"/api/v1/jobs/{second}").status_code == 204
    assert not folder.exists() and api.get(f"/api/v1/jobs/{second}").status_code == 404


def _detector() -> Any:
    """Fake Roboflow detector with one bus box."""
    from app.services.models.sources.roboflow.detector import RoboflowDetector

    return RoboflowDetector(FakeClient())


def test_running_job_cannot_be_deleted_and_can_be_cancelled(
    api: TestClient, settings: Settings, import_id: str
) -> None:
    """Delete of a running job is `409 job_running`; cancel sets the flag and answers `cancelling`."""
    job_id = api.post("/api/v1/jobs", json=body(import_id)).json()["job_id"]
    assert repository.claim_next(get_engine(settings), "w") == job_id
    deleted = api.delete(f"/api/v1/jobs/{job_id}")
    assert (deleted.status_code, deleted.json()["error"]["code"]) == (409, "job_running")
    cancelling = api.post(f"/api/v1/jobs/{job_id}/cancel")
    assert (cancelling.status_code, cancelling.json()) == (202, {"status": "cancelling"})
    assert repository.cancel_requested(get_engine(settings), job_id)
