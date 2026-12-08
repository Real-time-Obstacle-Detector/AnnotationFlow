"""HTTP routes of the presets service under `/api/v1/presets`."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Response, UploadFile
from sqlmodel import Session

from app.core.db import get_session
from app.core.errors import error_responses
from app.services.presets import controller
from app.services.presets.schemas import PresetCreated, PresetIn, PresetList, PresetOut

router = APIRouter(prefix="/presets", tags=["presets"])


@router.get("", response_model=PresetList, summary="List presets", description="All presets ordered by name.")
def list_presets(session: Session = Depends(get_session)) -> PresetList:
    """List presets."""
    return controller.list_presets(session)


@router.post(
    "",
    status_code=201,
    response_model=PresetCreated,
    summary="Create a preset",
    description="Stores a definition without source or secrets. The stage list is validated like a job.",
    responses=error_responses(409, 422),
)
def create_preset(body: PresetIn, session: Session = Depends(get_session)) -> PresetCreated:
    """Create a preset."""
    return controller.create(session, body)


@router.post(
    "/import",
    status_code=201,
    response_model=PresetCreated,
    summary="Import a preset from JSON",
    description="Multipart upload of a file produced by the export route.",
    responses=error_responses(409, 422),
)
async def import_preset(file: UploadFile = File(...), session: Session = Depends(get_session)) -> PresetCreated:
    """Import a preset file."""
    return controller.import_preset(session, await file.read())


@router.get(
    "/{preset_id}",
    response_model=PresetOut,
    summary="Get a preset",
    description="Full preset with its definition.",
    responses=error_responses(404),
)
def get_preset(preset_id: str, session: Session = Depends(get_session)) -> PresetOut:
    """Return one preset."""
    return controller.get(session, preset_id)


@router.put(
    "/{preset_id}",
    response_model=PresetOut,
    summary="Replace a preset",
    description="Full replace of name, description and definition.",
    responses=error_responses(404, 409, 422),
)
def replace_preset(preset_id: str, body: PresetIn, session: Session = Depends(get_session)) -> PresetOut:
    """Replace a preset."""
    return controller.replace(session, preset_id, body)


@router.delete(
    "/{preset_id}",
    status_code=204,
    summary="Delete a preset",
    description="Removes the preset. Jobs created from it are not affected.",
    responses=error_responses(404),
)
def delete_preset(preset_id: str, session: Session = Depends(get_session)) -> None:
    """Delete a preset."""
    controller.delete(session, preset_id)


@router.get(
    "/{preset_id}/export",
    summary="Export a preset as a JSON file",
    description="Downloads `preset-<name>.json`.",
    responses=error_responses(404),
)
def export_preset(preset_id: str, session: Session = Depends(get_session)) -> Response:
    """Download a preset as JSON."""
    filename, body = controller.export(session, preset_id)
    return Response(
        body, media_type="application/json", headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )
