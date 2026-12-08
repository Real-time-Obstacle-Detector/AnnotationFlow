"""HTTP route of the stats service: `GET /api/v1/jobs/{id}/stats`."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.core.errors import error_responses
from app.services.stats import controller
from app.services.stats.schemas import StatsOut

router = APIRouter(prefix="/jobs", tags=["stats"])


@router.get(
    "/{job_id}/stats",
    response_model=StatsOut,
    summary="Dataset statistics of a job",
    description="Split pie data (train, valid, test, not annotated), the duplicated, failed and skipped cards with "
    "reasons, boxes per class, images per source, and timings per stage. Partial while the job runs.",
    responses=error_responses(404),
)
def get_job_stats(job_id: str, settings: Settings = Depends(get_settings)) -> StatsOut:
    """Return the statistics."""
    return controller.job_stats(settings, job_id)
