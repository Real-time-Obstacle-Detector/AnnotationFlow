"""HTTP routes of the logs service under `/api/v1/jobs/{id}/logs`."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse

from app.core.config import Settings, get_settings
from app.core.errors import error_responses
from app.core.pagination import Page
from app.services.logs import controller
from app.services.logs.engine.search import LogQuery
from app.services.logs.schemas import LogFilesOut, LogRecord, TagsOut

router = APIRouter(prefix="/jobs/{job_id}/logs", tags=["logs"])
FILE_RESPONSE: dict[int | str, dict[str, Any]] = {
    200: {"content": {"application/octet-stream": {}}, "description": "File"}
}


@router.get(
    "",
    response_model=Page[LogRecord],
    summary="Search the logs of a job",
    description="Filters: repeatable `tag` (for example `#compress`), minimum `level` (`warning` keeps warnings and "
    "errors), `q` (every word must occur in the message, image name or tag), `image` (substring), `stage`. "
    "Paged with `page` and `page_size` (at most 500); `order` is `asc` or `desc`.",
    responses=error_responses(404, 422),
)
def search_logs(
    job_id: str,
    tag: Annotated[list[str] | None, Query()] = None,
    level: Literal["debug", "info", "warning", "error"] | None = None,
    q: str | None = None,
    image: str | None = None,
    stage: str | None = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(100, ge=1, le=500),
    order: Literal["asc", "desc"] = "asc",
    settings: Settings = Depends(get_settings),
) -> Page[LogRecord]:
    """Search `job.jsonl`."""
    query = LogQuery(tags=tuple(tag or ()), level=level, q=q, image=image, stage=stage)
    return controller.search_logs(settings, job_id, query, page, page_size, order)


@router.get(
    "/tags",
    response_model=TagsOut,
    summary="List log tags with counts",
    description="Every `#tag` that occurred, with how many lines, warnings and errors it has.",
    responses=error_responses(404),
)
def log_tags(job_id: str, settings: Settings = Depends(get_settings)) -> TagsOut:
    """Return tag counts."""
    return controller.tags(settings, job_id)


@router.get(
    "/files",
    response_model=LogFilesOut,
    summary="List the per-stage log files",
    description="The TXT files of a job: `job.txt` plus one per tag.",
    responses=error_responses(404),
)
def log_files(job_id: str, settings: Settings = Depends(get_settings)) -> LogFilesOut:
    """List TXT log files."""
    return controller.files(settings, job_id)


@router.get(
    "/files/{stage}.txt",
    response_class=FileResponse,
    summary="Download one stage log (TXT)",
    description="`stage` is the file name without `.txt`, for example `compress` or `job`.",
    responses={200: {"content": {"text/plain": {}}, "description": "Plain text"}, **error_responses(404)},
)
def download_stage_log(job_id: str, stage: str, settings: Settings = Depends(get_settings)) -> FileResponse:
    """Download a TXT log."""
    path = controller.stage_file(settings, job_id, stage)
    return FileResponse(path, media_type="text/plain; charset=utf-8", filename=f"{job_id}-{stage}.txt")


@router.get(
    "/archive",
    response_class=FileResponse,
    summary="Download all logs as a ZIP",
    description="The whole `logs/` folder: TXT files and `job.jsonl`.",
    responses={**FILE_RESPONSE, **error_responses(404)},
)
def download_log_archive(job_id: str, settings: Settings = Depends(get_settings)) -> FileResponse:
    """Download a ZIP of the logs."""
    return FileResponse(
        controller.archive(settings, job_id), media_type="application/zip", filename=f"{job_id}-logs.zip"
    )
