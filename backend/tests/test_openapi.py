"""OpenAPI snapshot: the route list is pinned and every v1 operation is documented (BE-12)."""

from __future__ import annotations

from app.main import app

EXPECTED_ROUTES = [
    ("GET", "/api/v1/health"),
    ("GET", "/api/v1/imports"),
    ("POST", "/api/v1/imports/archive"),
    ("POST", "/api/v1/imports/folder"),
    ("POST", "/api/v1/imports/gdrive"),
    ("POST", "/api/v1/imports/upload"),
    ("POST", "/api/v1/imports/video"),
    ("DELETE", "/api/v1/imports/{import_id}"),
    ("GET", "/api/v1/imports/{import_id}"),
    ("GET", "/api/v1/imports/{import_id}/events"),
    ("GET", "/api/v1/imports/{import_id}/files"),
    ("GET", "/api/v1/imports/{import_id}/files/{file_id}/thumb"),
    ("GET", "/api/v1/jobs"),
    ("POST", "/api/v1/jobs"),
    ("POST", "/api/v1/jobs/plan"),
    ("DELETE", "/api/v1/jobs/{job_id}"),
    ("GET", "/api/v1/jobs/{job_id}"),
    ("POST", "/api/v1/jobs/{job_id}/cancel"),
    ("GET", "/api/v1/jobs/{job_id}/logs"),
    ("GET", "/api/v1/jobs/{job_id}/logs/archive"),
    ("GET", "/api/v1/jobs/{job_id}/logs/files"),
    ("GET", "/api/v1/jobs/{job_id}/logs/files/{stage}.txt"),
    ("GET", "/api/v1/jobs/{job_id}/logs/tags"),
    ("GET", "/api/v1/jobs/{job_id}/stats"),
    ("GET", "/api/v1/jobs/{job_id}/outputs"),
    ("GET", "/api/v1/jobs/{job_id}/outputs/dataset.zip"),
    ("GET", "/api/v1/jobs/{job_id}/outputs/visualized.zip"),
    ("POST", "/api/v1/jobs/{job_id}/re-export"),
    ("GET", "/api/v1/jobs/{job_id}/events"),
    ("POST", "/api/v1/jobs/{job_id}/retry"),
    ("GET", "/api/v1/preprocess/augment/ops"),
    ("POST", "/api/v1/preprocess/augment/ops/{op}/preview"),
    ("POST", "/api/v1/preprocess/augment/plan"),
    ("POST", "/api/v1/preprocess/privacy/detect"),
    ("POST", "/api/v1/preprocess/privacy/models/download"),
    ("POST", "/api/v1/preprocess/privacy/preview"),
    ("GET", "/api/v1/preprocess/privacy/targets"),
    ("GET", "/api/v1/preprocess/compress/algorithms"),
    ("POST", "/api/v1/preprocess/compress/algorithms/{algo}/preview"),
    ("POST", "/api/v1/preprocess/compress/chain/preview"),
    ("GET", "/api/v1/preprocess/enhance/ops"),
    ("POST", "/api/v1/preprocess/enhance/ops/{op}/preview"),
    ("POST", "/api/v1/preprocess/enhance/chain/preview"),
    ("GET", "/api/v1/previews/{preview_id}/{kind}.webp"),
    ("GET", "/api/v1/presets"),
    ("POST", "/api/v1/presets"),
    ("POST", "/api/v1/presets/import"),
    ("DELETE", "/api/v1/presets/{preset_id}"),
    ("GET", "/api/v1/presets/{preset_id}"),
    ("PUT", "/api/v1/presets/{preset_id}"),
    ("GET", "/api/v1/presets/{preset_id}/export"),
    ("GET", "/api/v1/settings"),
    ("PATCH", "/api/v1/settings"),
    ("POST", "/api/v1/detect/preview"),
    ("GET", "/api/v1/downloads"),
    ("POST", "/api/v1/downloads"),
    ("GET", "/api/v1/downloads/{download_id}"),
    ("POST", "/api/v1/downloads/{download_id}/cancel"),
    ("GET", "/api/v1/downloads/{download_id}/events"),
    ("POST", "/api/v1/downloads/{download_id}/pause"),
    ("POST", "/api/v1/downloads/{download_id}/resume"),
    ("GET", "/api/v1/models/cache"),
    ("GET", "/api/v1/models/exports/{export_id}"),
    ("POST", "/api/v1/models/{model_id}/export-onnx"),
    ("POST", "/api/v1/models/cache/clean-partials"),
    ("GET", "/api/v1/models/catalog"),
    ("GET", "/api/v1/models/catalog/{catalog_id}"),
    ("GET", "/api/v1/models/catalog/{catalog_id}/classes"),
    ("GET", "/api/v1/fs/list"),
    ("POST", "/api/v1/models/custom"),
    ("POST", "/api/v1/models/custom/inspect"),
    ("POST", "/api/v1/models/custom/spec/parse"),
    ("POST", "/api/v1/models/custom/upload"),
    ("GET", "/api/v1/models/custom/{model_id}/adapter"),
    ("GET", "/api/v1/models/custom/{model_id}/model.yaml"),
    ("GET", "/api/v1/models/custom/{model_id}/spec"),
    ("PUT", "/api/v1/models/custom/{model_id}/spec"),
    ("GET", "/api/v1/models/installed"),
    ("DELETE", "/api/v1/models/{model_id}"),
    ("GET", "/api/v1/models/{model_id}"),
    ("POST", "/api/v1/models/{model_id}/test"),
    ("POST", "/api/v1/models/{model_id}/verify"),
    ("GET", "/api/v1/runtimes"),
    ("GET", "/api/v1/runtimes/hosts"),
    ("POST", "/api/v1/runtimes/hosts/{host_id}/stop"),
    ("GET", "/api/v1/runtimes/installs/{install_id}/events"),
    ("DELETE", "/api/v1/runtimes/{name}"),
    ("POST", "/api/v1/runtimes/{name}/install"),
    ("GET", "/api/v1/sources/roboflow/config"),
    ("POST", "/api/v1/sources/roboflow/test"),
    ("GET", "/api/v1/system/info"),
    ("GET", "/health"),
    ("POST", "/jobs"),
    ("GET", "/jobs/{job_id}"),
    ("GET", "/jobs/{job_id}/dataset"),
    ("GET", "/jobs/{job_id}/logs"),
]


def test_route_list_snapshot() -> None:
    """Adding or removing a route must be a deliberate change to this list."""
    schema = app.openapi()
    found = sorted((method.upper(), path) for path, operations in schema["paths"].items() for method in operations)
    assert found == sorted(EXPECTED_ROUTES)


def test_every_v1_operation_has_summary_description_and_success_response() -> None:
    """Routes carry a summary, a description and at least one documented success response."""
    for path, operations in app.openapi()["paths"].items():
        if not path.startswith("/api/v1"):
            continue
        for method, operation in operations.items():
            where = f"{method.upper()} {path}"
            assert operation.get("summary"), where
            assert operation.get("description"), where
            assert any(code.startswith("2") for code in operation["responses"]), where


def test_error_responses_use_the_standard_error_model() -> None:
    """Documented 4xx responses point at the shared `ErrorResponse` model."""
    operation = app.openapi()["paths"]["/api/v1/jobs/{job_id}"]["get"]
    assert operation["responses"]["404"]["content"]["application/json"]["schema"]["$ref"].endswith("/ErrorResponse")


def test_docs_live_under_the_api_prefix() -> None:
    """OpenAPI and Swagger UI are served under `/api/v1`."""
    from fastapi.testclient import TestClient

    client = TestClient(app)
    assert client.get("/api/v1/openapi.json").status_code == 200
    assert client.get("/api/v1/docs").status_code == 200
