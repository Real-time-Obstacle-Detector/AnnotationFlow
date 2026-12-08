"""HTTP middleware: request id echo and the `X-AnnotationFlow` guard for mutating `/api/v1` calls.

The guard is a cheap CSRF defence: a random web page cannot add a custom header
to a cross-origin request without a CORS preflight, which the API only allows for
the configured frontend origins. See docs: 10-backend/API-CONVENTIONS.
"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from app.core.config import get_settings
from app.core.errors import API_PREFIX, error_payload

CLIENT_HEADER = "X-AnnotationFlow"
REQUEST_ID_HEADER = "X-Request-Id"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def install_middleware(app: FastAPI) -> None:
    """Register request id and client header middleware (outermost last)."""

    @app.middleware("http")
    async def client_header_guard(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        """Reject mutating `/api/v1` requests that lack `X-AnnotationFlow: 1`."""
        if (
            request.url.path.startswith(API_PREFIX)
            and request.method not in SAFE_METHODS
            and get_settings().require_client_header
            and request.headers.get(CLIENT_HEADER) != "1"
        ):
            return JSONResponse(
                error_payload("missing_client_header", f"Mutating requests need the header {CLIENT_HEADER}: 1."),
                status_code=403,
            )
        return await call_next(request)

    @app.middleware("http")
    async def request_id(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        """Accept or create `X-Request-Id` and echo it on the response."""
        value = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        response = await call_next(request)
        response.headers[REQUEST_ID_HEADER] = value
        return response
