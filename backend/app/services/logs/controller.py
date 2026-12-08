"""Use cases of the logs service: search, tags, per-stage TXT downloads and the logs ZIP."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

from app.core.config import Settings
from app.core.errors import ApiError
from app.core.pagination import Page, make_page
from app.core.ports import JobRef, jobs_port
from app.services.logs.engine import search as engine
from app.services.logs.schemas import LogFile, LogFilesOut, LogRecord, TagCount, TagsOut

STAGE_NAME = re.compile(r"^[a-z0-9_-]+$")


def require_job(settings: Settings, job_id: str) -> JobRef:
    """Return the job reference or raise `404 job_not_found`."""
    ref = jobs_port().get(settings, job_id)
    if ref is None:
        raise ApiError("job_not_found", f"Job '{job_id}' was not found.", 404, {"job_id": job_id})
    return ref


def search_logs(
    settings: Settings,
    job_id: str,
    query: engine.LogQuery,
    page: int,
    page_size: int,
    order: str,
) -> Page[LogRecord]:
    """`GET /jobs/{id}/logs`: filter `job.jsonl` and return one page."""
    ref = require_job(settings, job_id)
    items, total = engine.search(ref.job_dir / "logs" / "job.jsonl", query, page, page_size, order == "desc")
    return make_page([LogRecord.model_validate(item) for item in items], page, page_size, total)


def tags(settings: Settings, job_id: str) -> TagsOut:
    """`GET /jobs/{id}/logs/tags`."""
    ref = require_job(settings, job_id)
    return TagsOut(tags=[TagCount(**entry) for entry in engine.tag_counts(ref.job_dir / "logs" / "job.jsonl")])


def files(settings: Settings, job_id: str) -> LogFilesOut:
    """`GET /jobs/{id}/logs/files`: the per-stage TXT files that exist."""
    ref = require_job(settings, job_id)
    logs_dir = ref.job_dir / "logs"
    entries = (
        [
            LogFile(name=path.name, bytes=path.stat().st_size, url=f"/api/v1/jobs/{job_id}/logs/files/{path.name}")
            for path in sorted(logs_dir.glob("*.txt"))
        ]
        if logs_dir.is_dir()
        else []
    )
    return LogFilesOut(files=entries)


def stage_file(settings: Settings, job_id: str, stage: str) -> Path:
    """`GET /jobs/{id}/logs/files/{stage}.txt`: path of one TXT file.

    Raises:
        ApiError: `404 log_file_not_found`; names other than `[a-z0-9_-]+` can never reach the disk.
    """
    ref = require_job(settings, job_id)
    path = ref.job_dir / "logs" / f"{stage}.txt"
    if not STAGE_NAME.match(stage) or not path.is_file():
        raise ApiError("log_file_not_found", f"No log file '{stage}.txt' for this job.", 404)
    return path


def archive(settings: Settings, job_id: str) -> Path:
    """`GET /jobs/{id}/logs/archive`: ZIP of the `logs/` folder (rebuilt on every request).

    Raises:
        ApiError: `404 log_file_not_found` when the job has no logs yet.
    """
    ref = require_job(settings, job_id)
    logs_dir = ref.job_dir / "logs"
    if not logs_dir.is_dir() or not any(logs_dir.iterdir()):
        raise ApiError("log_file_not_found", "This job has no logs yet.", 404)
    target = ref.job_dir / "export" / f"{job_id}-logs.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as handle:
        for path in sorted(logs_dir.iterdir()):
            if path.is_file():
                handle.write(path, f"logs/{path.name}")
    return target
