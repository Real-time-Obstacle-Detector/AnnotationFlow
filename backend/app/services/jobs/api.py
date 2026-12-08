"""HTTP routes of the jobs service under `/api/v1/jobs`. No business logic lives here."""

from __future__ import annotations

from collections.abc import AsyncIterable
from typing import Annotated

from fastapi import APIRouter, Depends, Header, Query
from fastapi.sse import EventSourceResponse, ServerSentEvent
from sqlalchemy import Engine
from sqlmodel import Session

from app.core.config import Settings, get_settings
from app.core.db import get_engine_dependency, get_session
from app.core.errors import error_responses
from app.core.pagination import Page
from app.core.sse import stream_job_events
from app.services.jobs import controller, repository
from app.services.jobs.schemas import CancelOut, JobCreated, JobOut, JobRequest, PlanResult, RetryRequest

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.post(
    "/plan",
    response_model=PlanResult,
    summary="Validate a job definition and estimate the run",
    description="Checks stage order and config, resolves the import and returns image counts, time, disk and RAM "
    "estimates and warnings. Has no side effects.",
    responses=error_responses(404, 409, 422),
)
def plan_job(request: JobRequest, settings: Settings = Depends(get_settings)) -> PlanResult:
    """Plan a job without creating it."""
    return controller.plan(settings, request)


@router.post(
    "",
    status_code=202,
    response_model=JobCreated,
    summary="Enqueue a job",
    description="Validates the definition, keeps run-time secrets in memory only and queues the job. "
    "Follow progress on `GET /jobs/{id}/events`.",
    responses=error_responses(400, 404, 409, 422),
)
def create_job(
    request: JobRequest,
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> JobCreated:
    """Create a queued job."""
    return controller.create(session, settings, request)


@router.get("", response_model=Page[JobOut], summary="List jobs", description="Newest first, optional status filter.")
def list_jobs(
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    status: str | None = None,
    session: Session = Depends(get_session),
) -> Page[JobOut]:
    """List jobs."""
    return controller.list_page(session, page, page_size, status)


@router.get(
    "/{job_id}",
    response_model=JobOut,
    summary="Get a job",
    description="Status, current stage and progress, definition, plan and summary.",
    responses=error_responses(404),
)
def get_job(job_id: str, session: Session = Depends(get_session)) -> JobOut:
    """Return one job."""
    return controller.get(session, job_id)


def _require_existing_job(job_id: str, session: Session = Depends(get_session)) -> str:
    """Dependency: 404 before the stream starts when the job does not exist."""
    controller.require_job(session, job_id)
    return job_id


@router.get(
    "/{job_id}/events",
    response_class=EventSourceResponse,
    summary="Stream job events (SSE)",
    description="Events: `job_status`, `stage_started`, `stage_finished`, `progress`, `log`, `log_dropped`, "
    "`resources`, `end`. Send `Last-Event-ID` to resume after a reconnect.",
    responses=error_responses(404),
)
async def job_events(
    job_id: Annotated[str, Depends(_require_existing_job)],
    engine: Engine = Depends(get_engine_dependency),
    last_event_id: Annotated[str | None, Header()] = None,
) -> AsyncIterable[ServerSentEvent]:
    """Stream the events of one job."""
    async for event in stream_job_events(engine, job_id, last_event_id, lambda: repository.is_terminal(engine, job_id)):
        yield event


@router.post(
    "/{job_id}/cancel",
    status_code=202,
    response_model=CancelOut,
    summary="Cancel a job",
    description="Queued jobs end at once; running jobs stop between images.",
    responses=error_responses(404, 409),
)
def cancel_job(job_id: str, session: Session = Depends(get_session)) -> CancelOut:
    """Cancel a queued or running job."""
    return controller.cancel(session, job_id)


@router.post(
    "/{job_id}/retry",
    status_code=202,
    response_model=JobCreated,
    summary="Retry a finished job",
    description="Creates a new job with the same definition. Send `roboflow.api_key` again if the first run used one.",
    responses=error_responses(400, 404, 409, 422),
)
def retry_job(
    job_id: str,
    request: RetryRequest | None = None,
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> JobCreated:
    """Retry a finished job."""
    return controller.retry(session, settings, job_id, request)


@router.delete(
    "/{job_id}",
    status_code=204,
    summary="Delete a job",
    description="Removes the rows and the job folder.",
    responses=error_responses(404, 409),
)
def delete_job(
    job_id: str,
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> None:
    """Delete a finished job."""
    controller.delete(session, settings, job_id)
