"""v0.1 routes (`/health`, `/jobs`, `/jobs/{id}`, `/jobs/{id}/logs`, `/jobs/{id}/dataset`) as thin adapters.

The old React frontend keeps working: these routes translate its multipart upload
and polling calls to the v0.2 job service and map the results back to the v0.1
shapes (`status`, `summary`, `logs`). They are removed in Phase 2 (see docs:
02-roboflow-workflow/API, "Legacy routes"). Jobs created before v0.2 are still
readable from `output/jobs/<id>`.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlmodel import Session

from app.core.config import Settings, get_settings
from app.core.db import get_session
from app.legacy.mapping import legacy_logs, legacy_status, legacy_summary
from app.pipeline.stage import DetectorFactory
from app.services.imports.controller import register_upload
from app.services.jobs import controller as jobs_controller
from app.services.jobs.models import Job
from app.worker.pipeline_worker import PipelineWorker

router = APIRouter(tags=["legacy"])


def get_detector_factory() -> DetectorFactory | None:
    """Dependency returning a detector factory override (tests); `None` uses the real factory."""
    return None


def _decode_runtime_config(raw_config: str | None) -> dict[str, Any]:
    """Decode optional JSON config submitted with a multipart job request."""
    if not raw_config:
        return {}
    try:
        payload = json.loads(raw_config)
    except json.JSONDecodeError as error:
        raise HTTPException(status_code=400, detail="config must be valid JSON") from error
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="config must be a JSON object")
    return {str(key).upper(): value for key, value in payload.items() if value not in (None, "")}


def _number(overrides: dict[str, Any], key: str, fallback: float) -> float:
    """Return a numeric override or the configured fallback."""
    if key not in overrides:
        return fallback
    try:
        return float(overrides[key])
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=f"{key} must be a number") from error


def _ratio(name: str, value: float) -> float:
    """Validate one split ratio value."""
    if value < 0 or value > 1:
        raise HTTPException(status_code=400, detail=f"{name} must be between 0 and 1")
    return value


def _boolean(overrides: dict[str, Any], key: str, fallback: bool) -> bool:
    """Return a boolean override or the configured fallback."""
    if key not in overrides:
        return fallback
    value = overrides[key]
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    raise HTTPException(status_code=400, detail=f"{key} must be a boolean")


def build_definition(settings: Settings, overrides: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """Translate the v0.1 UPPERCASE overrides plus `.env` defaults into a v0.2 job definition.

    Returns:
        `(definition_without_source, runtime_api_key_or_None)`.

    Raises:
        HTTPException: With the same messages v0.1 used.
    """
    api_key = str(overrides["ROBOFLOW_API_KEY"]) if "ROBOFLOW_API_KEY" in overrides else settings.roboflow_api_key
    if not api_key:
        raise HTTPException(status_code=500, detail="ROBOFLOW_API_KEY is not configured")
    train = _ratio("TRAIN_RATIO", _number(overrides, "TRAIN_RATIO", settings.train_ratio))
    val = _ratio("VAL_RATIO", _number(overrides, "VAL_RATIO", settings.val_ratio))
    test = _ratio("TEST_RATIO", _number(overrides, "TEST_RATIO", settings.test_ratio))
    if abs((train + val + test) - 1.0) > 1e-9:
        raise HTTPException(status_code=400, detail="TRAIN_RATIO + VAL_RATIO + TEST_RATIO must equal 1.0")
    roboflow = {
        "workspace_name": str(overrides.get("ROBOFLOW_WORKSPACE_NAME", settings.roboflow_workspace_name)),
        "workflow_id": str(overrides.get("ROBOFLOW_WORKFLOW_ID", settings.roboflow_workflow_id)),
        "use_cache": _boolean(overrides, "ROBOFLOW_USE_CACHE", settings.roboflow_use_cache),
    }
    definition = {
        "version": 1,
        "stages": [
            {"name": "validate", "config": {}},
            {
                "name": "detect",
                "config": {
                    "model_ref": "roboflow:default",
                    "conf": _number(overrides, "ROBOFLOW_CONFIDENCE", settings.roboflow_confidence),
                    "include_empty": settings.include_empty_labels,
                    "roboflow": roboflow,
                },
            },
            {"name": "split", "config": {"train": train, "val": val, "test": test, "seed": settings.split_seed}},
            {"name": "export", "config": {}},
        ],
    }
    return definition, (str(overrides["ROBOFLOW_API_KEY"]) if "ROBOFLOW_API_KEY" in overrides else None)


def _run_inline(settings: Settings, factory: DetectorFactory | None) -> None:
    """Run one queued job in the API process (only when `INLINE_WORKER=true`; dev and tests)."""
    PipelineWorker(settings, worker_id="inline", detector_factory=factory, tick_s=0.05).run_once()


@router.get("/health", summary="v0.1 health check", description="Legacy minimal health response.")
def legacy_health() -> dict[str, str]:
    """Return a minimal health response for local checks."""
    return {"status": "ok"}


@router.post("/jobs", summary="v0.1 create job", description="Multipart upload that queues a v0.2 job.")
def legacy_create_job(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    config: str | None = Form(None),
    settings: Settings = Depends(get_settings),
    session: Session = Depends(get_session),
    detector_factory: DetectorFactory | None = Depends(get_detector_factory),
) -> dict[str, Any]:
    """Create a processing job from uploaded images."""
    if not files:
        raise HTTPException(status_code=400, detail="At least one image file is required")
    definition, runtime_key = build_definition(settings, _decode_runtime_config(config))
    record = register_upload(session, settings, [(upload.filename, upload.file) for upload in files], "legacy upload")
    session.commit()  # the jobs service reads the import through its port in another session
    definition["source"] = {"import_id": record.id}
    block = {"api_key": runtime_key} if runtime_key else None
    job = jobs_controller.enqueue(session, settings, definition, block)
    session.commit()
    if settings.inline_worker:
        background_tasks.add_task(_run_inline, settings, detector_factory)
    return {"job_id": job.id, "status": "processing", "summary": {}}


def _legacy_job_dir(settings: Settings, job_id: str) -> Path:
    """Return the v0.1 job folder for ids created before v0.2."""
    return settings.output_dir / "jobs" / job_id


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL records from disk."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@router.get("/jobs/{job_id}", summary="v0.1 job status", description="Status and summary in the v0.1 shape.")
def legacy_get_job(
    job_id: str, settings: Settings = Depends(get_settings), session: Session = Depends(get_session)
) -> dict[str, Any]:
    """Return current job status and summary."""
    job = session.get(Job, job_id)
    if job is not None:
        return {"job_id": job_id, "status": legacy_status(job), "summary": legacy_summary(job)}
    job_dir = _legacy_job_dir(settings, job_id)
    if not job_dir.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    summary_path = job_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    status = str(summary.get("status", "completed")) if summary else "running"
    return {"job_id": job_id, "status": status, "summary": summary}


@router.get("/jobs/{job_id}/logs", summary="v0.1 job logs", description="Log records in the v0.1 shape.")
def legacy_get_job_logs(
    job_id: str, settings: Settings = Depends(get_settings), session: Session = Depends(get_session)
) -> dict[str, Any]:
    """Return structured logs for a job."""
    job = session.get(Job, job_id)
    if job is not None:
        records = _read_jsonl(Path(job.job_dir or "") / "logs" / "job.jsonl")
        return {"job_id": job_id, "logs": legacy_logs(records)}
    job_dir = _legacy_job_dir(settings, job_id)
    if not job_dir.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job_id": job_id, "logs": _read_jsonl(job_dir / "logs.jsonl")}


@router.get("/jobs/{job_id}/dataset", summary="v0.1 dataset ZIP", description="The YOLO dataset of a job as a ZIP.")
def legacy_download_dataset(
    job_id: str, settings: Settings = Depends(get_settings), session: Session = Depends(get_session)
) -> FileResponse:
    """Return the generated YOLO dataset as a ZIP file."""
    job = session.get(Job, job_id)
    job_dir = Path(job.job_dir or "") if job is not None else _legacy_job_dir(settings, job_id)
    dataset_dir = job_dir / "dataset"
    if not dataset_dir.exists():
        raise HTTPException(status_code=404, detail="Dataset not found")
    zip_path = job_dir / "dataset.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(dataset_dir.rglob("*")):
            if path.is_file():
                archive.write(path, arcname=Path("dataset") / path.relative_to(dataset_dir))
    return FileResponse(zip_path, media_type="application/zip", filename=f"{job_id}-dataset.zip")
