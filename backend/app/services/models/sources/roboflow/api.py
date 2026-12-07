"""HTTP routes of the Roboflow source under `/api/v1/sources/roboflow`."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.core.errors import error_responses
from app.services.models.sources.roboflow import controller
from app.services.models.sources.roboflow.schemas import RoboflowConfigOut, RoboflowTestIn, RoboflowTestOut

router = APIRouter(prefix="/sources/roboflow", tags=["roboflow"])


@router.get(
    "/config",
    response_model=RoboflowConfigOut,
    summary="Effective Roboflow defaults",
    description="Values from `.env` without the API key (`api_key_set` tells whether one exists).",
)
def get_config(settings: Settings = Depends(get_settings)) -> RoboflowConfigOut:
    """Return the effective `.env` defaults."""
    return controller.effective_config(settings)


@router.post(
    "/test",
    response_model=RoboflowTestOut,
    summary="Test Roboflow credentials",
    description="Runs the workflow on one tiny generated image. Overrides in the body take precedence over `.env`.",
    responses=error_responses(400, 401, 404, 502),
)
def test_roboflow(body: RoboflowTestIn, settings: Settings = Depends(get_settings)) -> RoboflowTestOut:
    """Check credentials and workflow."""
    return controller.check_connection(settings, body)
