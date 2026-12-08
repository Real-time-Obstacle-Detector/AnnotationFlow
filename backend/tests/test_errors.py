"""Tests for the error shape, handlers and the client header guard."""

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.core.errors import ApiError, install_error_handlers
from app.core.middleware import install_middleware


class Body(BaseModel):
    """Request body used to trigger validation errors."""

    name: str


def build_app() -> FastAPI:
    """Create a tiny app with the core error handling and a few probe routes."""
    app = FastAPI()
    install_error_handlers(app)
    install_middleware(app)

    @app.get("/api/v1/boom")
    def boom() -> None:
        raise ApiError("job_not_found", "No such job.", 404, {"job_id": "job_x"})

    @app.post("/api/v1/things")
    def things(body: Body) -> dict[str, str]:
        return {"name": body.name}

    @app.post("/legacy")
    def legacy(body: Body) -> dict[str, str]:
        return {"name": body.name}

    return app


def test_api_error_shape() -> None:
    """ApiError renders `{error: {code, message, details}}` with its status."""
    response = TestClient(build_app()).get("/api/v1/boom")
    assert response.status_code == 404
    assert response.json() == {
        "error": {"code": "job_not_found", "message": "No such job.", "details": {"job_id": "job_x"}}
    }


def test_validation_error_shape_lists_fields() -> None:
    """Request validation errors are `422 validation_error` with `details.fields`."""
    response = TestClient(build_app()).post("/api/v1/things", json={}, headers={"X-AnnotationFlow": "1"})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert error["details"]["fields"][0]["field"] == "body.name"


def test_unknown_route_uses_not_found_shape() -> None:
    """Framework 404s under `/api/v1` use the standard shape."""
    response = TestClient(build_app()).get("/api/v1/nope")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_missing_client_header_is_forbidden() -> None:
    """Mutating `/api/v1` calls without `X-AnnotationFlow: 1` get `403 missing_client_header`."""
    client = TestClient(build_app())
    response = client.post("/api/v1/things", json={"name": "a"})
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "missing_client_header"
    assert client.post("/api/v1/things", json={"name": "a"}, headers={"X-AnnotationFlow": "1"}).status_code == 200


def test_get_and_legacy_routes_skip_the_guard_and_keep_detail_shape() -> None:
    """Safe methods and routes outside `/api/v1` are not guarded; legacy errors keep `detail`."""
    client = TestClient(build_app())
    assert client.get("/api/v1/boom").status_code == 404
    response = client.post("/legacy", json={})
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)


def test_request_id_is_echoed_or_generated() -> None:
    """`X-Request-Id` is echoed when sent and generated otherwise."""
    client = TestClient(build_app())
    assert client.get("/api/v1/boom", headers={"X-Request-Id": "abc"}).headers["x-request-id"] == "abc"
    assert client.get("/api/v1/boom").headers["x-request-id"]
