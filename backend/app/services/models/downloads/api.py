"""HTTP routes of downloads under `/api/v1/downloads`."""

from __future__ import annotations

from collections.abc import AsyncIterable
from typing import Annotated

from fastapi import APIRouter, Depends, Header
from fastapi.sse import EventSourceResponse, ServerSentEvent
from sqlalchemy import Engine

from app.core.config import Settings, get_settings
from app.core.db import get_engine_dependency
from app.core.errors import error_responses
from app.core.sse import stream_job_events
from app.services.models.downloads import controller
from app.services.models.downloads.schemas import (
    CancelRequest,
    DownloadList,
    ModelDownloadOut,
    ResumeRequest,
    StartOut,
    StartRequest,
)

router = APIRouter(prefix="/downloads", tags=["downloads"])


@router.post(
    "",
    status_code=202,
    response_model=StartOut,
    summary="Download a catalog model",
    description="Starts or resumes a download. The licence must be accepted. A token is held in memory for this "
    "download only and never stored or logged.",
    responses=error_responses(400, 404, 409, 507),
)
def start_download(
    body: StartRequest, engine: Engine = Depends(get_engine_dependency), settings: Settings = Depends(get_settings)
) -> StartOut:
    """Start a download."""
    return controller.start(settings, engine, body)


@router.get("", response_model=DownloadList, summary="List downloads", description="Recent downloads, newest first.")
def list_downloads(engine: Engine = Depends(get_engine_dependency)) -> DownloadList:
    """List downloads."""
    return controller.list_downloads(engine)


@router.get(
    "/{download_id}",
    response_model=ModelDownloadOut,
    summary="Read one download",
    description="Status and byte counts.",
    responses=error_responses(404),
)
def read_download(download_id: str, engine: Engine = Depends(get_engine_dependency)) -> ModelDownloadOut:
    """Read a download."""
    return controller.view(controller.require(engine, download_id))


def _existing(download_id: str, engine: Engine = Depends(get_engine_dependency)) -> str:
    """Dependency: 404 before the stream starts."""
    controller.require(engine, download_id)
    return download_id


@router.get(
    "/{download_id}/events",
    response_class=EventSourceResponse,
    summary="Stream download progress (SSE)",
    description="Events: `progress`, `status`, `end`. Send `Last-Event-ID` to resume.",
    responses=error_responses(404),
)
async def download_events(
    download_id: Annotated[str, Depends(_existing)],
    engine: Engine = Depends(get_engine_dependency),
    last_event_id: Annotated[str | None, Header()] = None,
) -> AsyncIterable[ServerSentEvent]:
    """Stream events."""
    async for event in stream_job_events(
        engine, download_id, last_event_id, lambda: controller.is_finished(engine, download_id)
    ):
        yield event


@router.post(
    "/{download_id}/pause",
    status_code=202,
    summary="Pause a download",
    description="Keeps the partial files.",
    responses=error_responses(404, 409),
)
def pause_download(download_id: str, engine: Engine = Depends(get_engine_dependency)) -> None:
    """Pause."""
    controller.pause(engine, download_id)


@router.post(
    "/{download_id}/resume",
    status_code=202,
    response_model=StartOut,
    summary="Resume a download",
    description="Continues from the partial files. A gated model needs the token again.",
    responses=error_responses(400, 404, 409),
)
def resume_download(
    download_id: str, body: ResumeRequest | None = None, engine: Engine = Depends(get_engine_dependency)
) -> StartOut:
    """Resume."""
    return controller.resume(engine, download_id, body.token if body else None)


@router.post(
    "/{download_id}/cancel",
    status_code=202,
    summary="Cancel a download",
    description="Optionally deletes the partial files.",
    responses=error_responses(404, 409),
)
def cancel_download(
    download_id: str,
    body: CancelRequest | None = None,
    engine: Engine = Depends(get_engine_dependency),
    settings: Settings = Depends(get_settings),
) -> None:
    """Cancel."""
    controller.cancel(settings, engine, download_id, (body or CancelRequest()).delete_partial)
