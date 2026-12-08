"""HTTP routes of the outputs: download ZIPs and export an existing job again."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends
from fastapi.responses import FileResponse

from app.core.config import Settings, get_settings
from app.core.errors import error_responses
from app.services.exports import controller
from app.services.exports.schemas import OutputsOut, ReExportIn, ReExportOut

router = APIRouter(prefix="/jobs", tags=["outputs"])
ZIP_RESPONSE: dict[int | str, dict[str, Any]] = {
    200: {"content": {"application/zip": {}}, "description": "ZIP archive"}
}


@router.get(
    "/{job_id}/outputs",
    response_model=OutputsOut,
    summary="List the downloads of a job",
    description="Which ZIPs are ready (with size and URL), which formats the dataset has and the state of a re-export.",
    responses=error_responses(404),
)
def get_outputs(job_id: str, settings: Settings = Depends(get_settings)) -> OutputsOut:
    """Return the downloads of a job."""
    return controller.outputs(settings, job_id)


@router.get(
    "/{job_id}/outputs/dataset.zip",
    response_class=FileResponse,
    summary="Download the dataset ZIP",
    description="Dataset, annotations in the chosen formats, stats and logs (and the drawn-box folder when requested). "
    "Built at export time.",
    responses={**ZIP_RESPONSE, **error_responses(404)},
)
def download_dataset(job_id: str, settings: Settings = Depends(get_settings)) -> FileResponse:
    """Download `<job_id>-dataset.zip`."""
    path = controller.zip_path(settings, job_id, "dataset")
    return FileResponse(path, media_type="application/zip", filename=f"{job_id}-dataset.zip")


@router.get(
    "/{job_id}/outputs/visualized.zip",
    response_class=FileResponse,
    summary="Download the drawn-box images ZIP",
    description="The images with coloured boxes, labels and confidence, plus `LEGEND.md`.",
    responses={**ZIP_RESPONSE, **error_responses(404)},
)
def download_visualized(job_id: str, settings: Settings = Depends(get_settings)) -> FileResponse:
    """Download `<job_id>-visualized.zip`."""
    path = controller.zip_path(settings, job_id, "visualized")
    return FileResponse(path, media_type="application/zip", filename=f"{job_id}-visualized.zip")


@router.post(
    "/{job_id}/re-export",
    status_code=202,
    response_model=ReExportOut,
    summary="Export a finished job again",
    description="Writes other formats or the drawn-box folder without running detection again. Poll "
    "`GET /jobs/{id}/outputs` until `export_state` is `ready`.",
    responses=error_responses(404, 409, 422),
)
def re_export(
    job_id: str,
    request: ReExportIn,
    background: BackgroundTasks,
    settings: Settings = Depends(get_settings),
) -> ReExportOut:
    """Start a re-export in the background."""
    out, chosen = controller.start_re_export(settings, job_id, request)
    background.add_task(controller.run_re_export, settings, job_id, chosen)
    return out
