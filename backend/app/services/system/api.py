"""HTTP routes of the system service: `/health`, `/system/info` and `/settings`."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import Engine

from app.core.config import Settings, get_settings
from app.core.db import get_engine_dependency
from app.core.errors import error_responses
from app.services.system import controller
from app.services.system.schemas import HealthOut, SettingsOut, SettingsPatch, SystemInfoOut

router = APIRouter(tags=["system"])


@router.get(
    "/health",
    response_model=HealthOut,
    summary="Health check",
    description="Reports the API version, database reachability and whether a worker supervisor is alive.",
)
def get_health(
    engine: Engine = Depends(get_engine_dependency), settings: Settings = Depends(get_settings)
) -> HealthOut:
    """Return service health."""
    return controller.health(engine, settings)


@router.get(
    "/system/info",
    response_model=SystemInfoOut,
    summary="Machine and accelerator info",
    description="OS, CPU cores, RAM, GPUs, available accelerators and runtime env state.",
)
def get_system_info(
    engine: Engine = Depends(get_engine_dependency), settings: Settings = Depends(get_settings)
) -> SystemInfoOut:
    """Return machine facts."""
    return controller.system_info(engine, settings)


@router.get(
    "/settings",
    response_model=SettingsOut,
    summary="Read settings",
    description="Models folder, worker count, default device and whether intermediates are kept.",
)
def get_app_settings(
    engine: Engine = Depends(get_engine_dependency), settings: Settings = Depends(get_settings)
) -> SettingsOut:
    """Return effective settings."""
    return controller.effective_settings(engine, settings)


@router.patch(
    "/settings",
    response_model=SettingsOut,
    summary="Change settings",
    description="Changing `models_dir` does not move existing models.",
    responses=error_responses(400, 422),
)
def patch_app_settings(
    patch: SettingsPatch,
    engine: Engine = Depends(get_engine_dependency),
    settings: Settings = Depends(get_settings),
) -> SettingsOut:
    """Persist settings."""
    return controller.patch_settings(engine, settings, patch)
