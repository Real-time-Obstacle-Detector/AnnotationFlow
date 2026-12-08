"""HTTP route that serves stored preview images."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse

from app.core.config import Settings, get_settings
from app.core.errors import error_responses
from app.core.preprocess import PreviewStore

router = APIRouter(prefix="/previews", tags=["previews"])


@router.get(
    "/{preview_id}/{kind}.webp",
    response_class=FileResponse,
    summary="Get a preview image",
    description="`kind` is `before`, `after` or `overlay`. Previews are kept for one hour.",
    responses={200: {"content": {"image/webp": {}}, "description": "WebP image"}, **error_responses(404)},
)
def get_preview(preview_id: str, kind: str, settings: Settings = Depends(get_settings)) -> FileResponse:
    """Return one preview image or `404 preview_expired`."""
    return FileResponse(PreviewStore(settings).path(preview_id, kind), media_type="image/webp")
