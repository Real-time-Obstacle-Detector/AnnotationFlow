"""HTTP routes of ONNX export."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import Engine

from app.core.config import Settings, get_settings
from app.core.db import get_engine_dependency
from app.core.errors import error_responses
from app.services.models.export import controller
from app.services.models.export.schemas import ExportRequest, ExportStarted, ExportStatus

router = APIRouter(prefix="/models", tags=["export"])


@router.get(
    "/exports/{export_id}",
    response_model=ExportStatus,
    summary="Read an ONNX export",
    description="Poll until `completed` (with the new model's id) or `failed`.",
    responses=error_responses(404),
)
def read_export(export_id: str) -> ExportStatus:
    """Read the status."""
    return controller.status(export_id)


@router.post(
    "/{model_id}/export-onnx",
    status_code=202,
    response_model=ExportStarted,
    summary="Export a model to ONNX",
    description="Creates a new model under My models. Ultralytics checkpoints, RT-DETR and D-FINE.",
    responses=error_responses(404, 409, 422),
)
def export_onnx(
    model_id: str,
    body: ExportRequest | None = None,
    engine: Engine = Depends(get_engine_dependency),
    settings: Settings = Depends(get_settings),
) -> ExportStarted:
    """Start an export."""
    return controller.start(settings, engine, model_id, body or ExportRequest())
