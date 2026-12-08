"""Use cases of the jobs service: plan, enqueue, read, cancel, retry and delete jobs.

The controller validates beyond the schema (stage order, import existence, model
source), turns secrets into in-memory vault entries and writes the `jobs` row.
Workers pick the row up; nothing here runs a pipeline.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from sqlalchemy import Engine
from sqlmodel import Session

from app.core.config import Settings
from app.core.errors import ApiError
from app.core.events import insert_event
from app.core.ids import new_id
from app.core.logging import register_secret
from app.core.pagination import Page, make_page
from app.core.ports import ImportInfo, JobRef, imports_port, models_port, presets_port
from app.core.secrets import vault
from app.core.timeutil import iso_z
from app.pipeline.definition import ROBOFLOW_KEY, JobDefinition, extract_secrets
from app.pipeline.planner import PlanResult, plan_definition
from app.services.jobs import repository
from app.services.jobs.models import Job
from app.services.jobs.schemas import CancelOut, JobCreated, JobOut, JobProgress, JobRequest, RetryRequest


def _resolve_import(settings: Settings, definition: JobDefinition, required: bool) -> ImportInfo | None:
    """Look up the import named by `source`, raising `404 import_not_found` if it is unknown."""
    import_id = definition.source.import_id if definition.source else None
    if not import_id:
        if required:
            raise ApiError("source_required", "The job needs source.import_id.", 422)
        return None
    info = imports_port().get(settings, import_id)
    if info is None:
        raise ApiError("import_not_found", f"Import '{import_id}' was not found.", 404, {"import_id": import_id})
    if info.status != "ready":
        raise ApiError(
            "import_not_ready",
            f"Import '{import_id}' is {info.status}; wait until it is ready.",
            409,
            {"import_id": import_id, "status": info.status},
        )
    return info


def _definition_from_request(settings: Settings, request: JobRequest) -> dict[str, Any]:
    """Build the raw definition dict from a request, expanding `preset_id` when given."""
    if request.preset_id:
        if request.stages:
            raise ApiError("ambiguous_definition", "Send either preset_id or stages, not both.", 422)
        stored = presets_port().get_definition(settings, request.preset_id)
        if stored is None:
            raise ApiError("preset_not_found", f"Preset '{request.preset_id}' was not found.", 404)
        raw = dict(stored)
        raw["source"] = request.source.model_dump() if request.source else None
        if request.name:
            raw["name"] = request.name
        return raw
    return request.model_dump(exclude={"preset_id", "roboflow"}, mode="json")


def _check_model_sources(settings: Settings, definition: JobDefinition) -> None:
    """Reject detect stages whose local model cannot run (unknown, changed, or its runtime is not installed)."""
    for spec in definition.stages:
        if spec.name == "detect":
            models_port().check_detect(settings, spec.config)


def _uses_roboflow(definition: JobDefinition) -> bool:
    """Return whether the definition has a detect stage that uses Roboflow."""
    return any(
        spec.name == "detect" and str(spec.config.get("model_ref", "roboflow:default")).startswith("roboflow:")
        for spec in definition.stages
    )


def plan(settings: Settings, request: JobRequest) -> PlanResult:
    """Validate a request and return the pre-run estimate. No side effects."""
    raw, _ = extract_secrets(_definition_from_request(settings, request))
    definition = JobDefinition.model_validate(raw)
    info = _resolve_import(settings, definition, required=False)
    _check_model_sources(settings, definition)
    return plan_definition(definition, settings, info.file_count if info else 0)


def _roboflow_block(request: JobRequest) -> dict[str, Any] | None:
    """Return the top-level `roboflow` secrets block of a request as a dict."""
    if request.roboflow and request.roboflow.api_key:
        return {"api_key": request.roboflow.api_key}
    return None


def enqueue(
    session: Session,
    settings: Settings,
    raw_definition: dict[str, Any],
    roboflow_block: dict[str, Any] | None = None,
    retry_of: str | None = None,
) -> Job:
    """Validate a raw definition, store the clean copy and queue the job.

    Raises:
        ApiError: For invalid definitions, unknown imports or a missing Roboflow key.
    """
    clean, secrets = extract_secrets(raw_definition, roboflow_block)
    definition = JobDefinition.model_validate(clean)
    info = _resolve_import(settings, definition, required=True)
    assert info is not None
    _check_model_sources(settings, definition)
    result = plan_definition(definition, settings, info.file_count)
    if _uses_roboflow(definition) and not (secrets.get(ROBOFLOW_KEY) or settings.roboflow_api_key):
        raise ApiError("roboflow_key_missing", "ROBOFLOW_API_KEY is not configured", 400)

    job_id = new_id("job")
    job = Job(
        id=job_id,
        definition_json=json.dumps(clean, sort_keys=True),
        plan_json=result.model_dump_json(),
        retry_of=retry_of,
        job_dir=str(settings.jobs_dir / job_id),
    )
    repository.insert_job(session, job)
    if secrets:
        vault.put(job_id, secrets, settings.job_secret_ttl_s)
        register_secret(secrets.get(ROBOFLOW_KEY))
    return job


def create(session: Session, settings: Settings, request: JobRequest) -> JobCreated:
    """`POST /jobs`: enqueue a job and return its id."""
    job = enqueue(session, settings, _definition_from_request(settings, request), _roboflow_block(request))
    return JobCreated(job_id=job.id, status=job.status)


def to_out(engine: Engine, job: Job) -> JobOut:
    """Convert a row to the API shape, adding the latest stage and progress from events."""
    stage: str | None = None
    progress: JobProgress | None = None
    if job.status == "running":
        started = repository.latest_event(engine, job.id, "stage_started")
        stage = started["stage"] if started else None
        latest = repository.latest_event(engine, job.id, "progress")
        if latest:
            progress = JobProgress(done=latest["done"], total=latest["total"])
    return JobOut(
        id=job.id,
        status=job.status,
        stage=stage,
        progress=progress,
        attempt=job.attempt,
        retry_of=job.retry_of,
        definition=json.loads(job.definition_json),
        plan=json.loads(job.plan_json) if job.plan_json else None,
        summary=json.loads(job.summary_json) if job.summary_json else None,
        created_at=iso_z(job.created_at) or "",
        started_at=iso_z(job.started_at),
        finished_at=iso_z(job.finished_at),
    )


def require_job(session: Session, job_id: str) -> Job:
    """Return the job or raise `404 job_not_found`."""
    job = repository.get_job(session, job_id)
    if job is None:
        raise ApiError("job_not_found", f"Job '{job_id}' was not found.", 404, {"job_id": job_id})
    return job


def get(session: Session, job_id: str) -> JobOut:
    """`GET /jobs/{id}`."""
    return to_out(session.get_bind().engine, require_job(session, job_id))


def list_page(session: Session, page: int, page_size: int, status: str | None) -> Page[JobOut]:
    """`GET /jobs`: newest first."""
    rows, total = repository.list_jobs(session, page, page_size, status)
    engine = session.get_bind().engine
    return make_page([to_out(engine, row) for row in rows], page, page_size, total)


def cancel(session: Session, job_id: str) -> CancelOut:
    """`POST /jobs/{id}/cancel`: queued jobs end at once, running jobs stop between items."""
    job = require_job(session, job_id)
    if job.status not in ("queued", "running"):
        raise ApiError("job_not_running", "Only queued or running jobs can be cancelled.", 409)
    if repository.mark_cancelled_if_queued(session, job_id):
        session.commit()
        insert_event(session.get_bind().engine, job_id, "job_status", {"status": "cancelled", "attempt": job.attempt})
        vault.take(job_id)
        return CancelOut(status="cancelled")
    repository.request_cancel(session, job_id)
    return CancelOut(status="cancelling")


def retry(session: Session, settings: Settings, job_id: str, request: RetryRequest | None = None) -> JobCreated:
    """`POST /jobs/{id}/retry`: new job with the same definition."""
    job = require_job(session, job_id)
    if job.status not in repository.TERMINAL:
        raise ApiError("job_not_finished", "Only finished jobs can be retried.", 409)
    block = None
    if request and request.roboflow and request.roboflow.api_key:
        block = {"api_key": request.roboflow.api_key}
    new_job = enqueue(session, settings, json.loads(job.definition_json), block, retry_of=job_id)
    return JobCreated(job_id=new_job.id, status=new_job.status)


def delete(session: Session, settings: Settings, job_id: str) -> None:
    """`DELETE /jobs/{id}`: remove rows and the job folder."""
    job = require_job(session, job_id)
    if job.status == "running":
        raise ApiError("job_running", "Cancel the job before deleting it.", 409)
    repository.delete_job(session, job_id)
    folder = settings.jobs_dir / job_id
    if folder.is_dir():
        shutil.rmtree(folder, ignore_errors=True)


class JobsAdapter:
    """`JobsPort` backed by the `jobs` table: gives the stats, logs and outputs services a job's folder and status."""

    def get(self, settings: Settings, job_id: str) -> JobRef | None:
        """Return the job reference or `None`."""
        from app.core.db import get_engine, session_scope

        with session_scope(get_engine(settings)) as session:
            job = repository.get_job(session, job_id)
            if job is None:
                return None
            return JobRef(id=job.id, status=job.status, job_dir=Path(job.job_dir or settings.jobs_dir / job.id))

    def models_in_use(self, settings: Settings) -> set[str]:
        """Model references (and `catalog:<refiner>`) of every queued or running job."""
        from app.core.db import get_engine, session_scope

        used: set[str] = set()
        with session_scope(get_engine(settings)) as session:
            for status in ("queued", "running"):
                for job in repository.list_jobs(session, 1, 1000, status)[0]:
                    for stage in json.loads(job.definition_json).get("stages", []):
                        config = stage.get("config", {})
                        if stage.get("name") != "detect":
                            continue
                        used.add(str(config.get("model_ref", "")))
                        if config.get("refine"):
                            used.add(f"catalog:{config['refine']}")
        return used
