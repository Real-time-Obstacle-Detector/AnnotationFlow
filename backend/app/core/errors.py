"""API error type, error response shape and exception handlers.

Routes under `/api/v1` always answer errors as
`{"error": {"code": "snake_case", "message": "Human sentence.", "details": {...}?}}`.
The v0.1 routes outside that prefix keep FastAPI's `{"detail": ...}` shape so the
old frontend keeps working. See docs: 10-backend/API-CONVENTIONS.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

API_PREFIX = "/api/v1"

_STATUS_CODES = {
    400: "bad_request",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    422: "validation_error",
    500: "internal_error",
    502: "bad_gateway",
}


class ApiError(Exception):
    """An error with a stable machine code, a human message and an HTTP status."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details


class ErrorBody(BaseModel):
    """Inner object of the error response."""

    code: str
    message: str
    details: dict[str, Any] | None = None


class ErrorResponse(BaseModel):
    """Error response model used in OpenAPI `responses=`."""

    error: ErrorBody


def error_responses(*statuses: int) -> dict[int | str, dict[str, Any]]:
    """Return an OpenAPI `responses=` mapping that documents the error shape for each status."""
    return {status: {"model": ErrorResponse, "description": _STATUS_CODES.get(status, "Error")} for status in statuses}


def error_payload(code: str, message: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build the JSON body of an error response."""
    error: dict[str, Any] = {"code": code, "message": message}
    if details:
        error["details"] = details
    return {"error": error}


def _is_v1(request: Request) -> bool:
    """Return whether the request targets the v1 API (new error shape)."""
    return request.url.path.startswith(API_PREFIX)


async def _api_error_handler(request: Request, exc: Exception) -> Response:
    """Render an `ApiError` as the standard error body."""
    assert isinstance(exc, ApiError)
    body = error_payload(exc.code, exc.message, exc.details)
    if not _is_v1(request):
        # Legacy routes only know `detail`.
        body = {"detail": exc.message}
    return JSONResponse(body, status_code=exc.status_code)


async def _validation_handler(request: Request, exc: Exception) -> Response:
    """Render request validation errors as `422 validation_error` with `details.fields`."""
    assert isinstance(exc, RequestValidationError)
    if not _is_v1(request):
        return await request_validation_exception_handler(request, exc)
    fields = [
        {"field": ".".join(str(part) for part in error["loc"]), "message": error["msg"], "type": error["type"]}
        for error in exc.errors()
    ]
    return JSONResponse(
        error_payload("validation_error", "The request is not valid.", {"fields": fields}),
        status_code=422,
    )


async def _http_handler(request: Request, exc: Exception) -> Response:
    """Render framework HTTP errors (404, 405, ...) in the standard shape under `/api/v1`."""
    assert isinstance(exc, StarletteHTTPException)
    if not _is_v1(request):
        return await http_exception_handler(request, exc)
    code = _STATUS_CODES.get(exc.status_code, "http_error")
    message = exc.detail if isinstance(exc.detail, str) else "Request failed."
    return JSONResponse(error_payload(code, message), status_code=exc.status_code, headers=exc.headers)


def install_error_handlers(app: FastAPI) -> None:
    """Register the error handlers on the application."""
    app.add_exception_handler(ApiError, _api_error_handler)
    app.add_exception_handler(RequestValidationError, _validation_handler)
    app.add_exception_handler(StarletteHTTPException, _http_handler)
