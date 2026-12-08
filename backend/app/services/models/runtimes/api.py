"""HTTP routes of the runtimes service under `/api/v1/runtimes`."""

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
from app.services.models.runtimes import controller
from app.services.models.runtimes.schemas import HostList, InstallAccepted, InstallRequest, RuntimeList

router = APIRouter(prefix="/runtimes", tags=["runtimes"])


@router.get(
    "",
    response_model=RuntimeList,
    summary="List runtime envs",
    description="The four runtime envs (`rt-onnx`, `rt-torch`, `rt-tf`, `rt-transformers`) with their state: "
    "`missing`, `installing`, `ready` or `broken`.",
)
def list_runtimes(
    engine: Engine = Depends(get_engine_dependency), settings: Settings = Depends(get_settings)
) -> RuntimeList:
    """List runtime envs."""
    return RuntimeList(items=controller.list_runtimes(settings, engine))


@router.get(
    "/hosts",
    response_model=HostList,
    summary="List loaded model hosts",
    description="Running runtime host processes (one per loaded model), across the API and the workers.",
)
def list_hosts(settings: Settings = Depends(get_settings)) -> HostList:
    """List running hosts."""
    return controller.list_hosts(settings)


@router.post(
    "/hosts/{host_id}/stop",
    status_code=204,
    summary="Unload a model host",
    description="Stops the host process and frees its memory.",
    responses=error_responses(404),
)
def stop_host(host_id: str, settings: Settings = Depends(get_settings)) -> None:
    """Stop one host."""
    controller.stop_host(settings, host_id)


def _require_install(install_id: str, engine: Engine = Depends(get_engine_dependency)) -> str:
    """Dependency: 404 before the stream starts when the install is unknown."""
    controller.require_install(engine, install_id)
    return install_id


@router.get(
    "/installs/{install_id}/events",
    response_class=EventSourceResponse,
    summary="Stream the progress of a runtime install (SSE)",
    description="Events: `job_status` (`running`, `completed`, `failed`), `stage_started`, `progress`, `log`, `end`. "
    "Send `Last-Event-ID` to resume.",
    responses=error_responses(404),
)
async def install_events(
    install_id: Annotated[str, Depends(_require_install)],
    engine: Engine = Depends(get_engine_dependency),
    last_event_id: Annotated[str | None, Header()] = None,
) -> AsyncIterable[ServerSentEvent]:
    """Stream install events."""
    async for event in stream_job_events(
        engine, install_id, last_event_id, lambda: controller.install_is_finished(engine, install_id)
    ):
        yield event


@router.post(
    "/{name}/install",
    status_code=202,
    response_model=InstallAccepted,
    summary="Install a runtime env",
    description="Creates the env with `uv` in the background. Calling this endpoint is the user's confirmation; "
    "the UI shows the estimated size first. Follow `events_url`.",
    responses=error_responses(404, 409, 500, 507),
)
def install_runtime(
    name: str,
    body: InstallRequest | None = None,
    engine: Engine = Depends(get_engine_dependency),
    settings: Settings = Depends(get_settings),
) -> InstallAccepted:
    """Start an install."""
    return controller.install(settings, engine, name, (body or InstallRequest()).accelerator)


@router.delete(
    "/{name}",
    status_code=204,
    summary="Remove a runtime env",
    description="Deletes the env folder.",
    responses=error_responses(404, 409),
)
def remove_runtime(
    name: str, engine: Engine = Depends(get_engine_dependency), settings: Settings = Depends(get_settings)
) -> None:
    """Delete an env."""
    controller.remove(settings, engine, name)
