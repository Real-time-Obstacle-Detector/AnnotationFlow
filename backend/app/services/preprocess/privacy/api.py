"""HTTP routes of the privacy service under `/preprocess/privacy`."""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends

from app.core.config import Settings, get_settings
from app.core.errors import error_responses
from app.services.preprocess.privacy import controller
from app.services.preprocess.privacy.schemas import (
    DetectIn,
    DetectOut,
    DownloadIn,
    DownloadOut,
    PreviewIn,
    PrivacyPreviewOut,
    TargetsOut,
)

router = APIRouter(prefix="/preprocess/privacy", tags=["preprocess-privacy"])


@router.get(
    "/targets",
    response_model=TargetsOut,
    summary="List the privacy detectors and their model state",
    description="Face and plate detectors with state (`ready`, `not_downloaded`, `downloading`, `corrupt`, `error`), "
    "licence, source and the sha256 recorded at first download.",
)
def list_targets(settings: Settings = Depends(get_settings)) -> TargetsOut:
    """Return the detectors and the limits note."""
    return controller.list_targets(settings)


@router.post(
    "/models/download",
    status_code=202,
    response_model=DownloadOut,
    summary="Download the privacy model files",
    description="Fetches the YuNet and LPD-YuNet weights (under 1 MB each) from Hugging Face into the models folder. "
    "Requires `confirm: true`; poll `GET /preprocess/privacy/targets` for the state. The sha256 is recorded at the "
    "first download.",
    responses=error_responses(422),
)
def download_models(
    body: DownloadIn, background: BackgroundTasks, settings: Settings = Depends(get_settings)
) -> DownloadOut:
    """Start the confirmed download in the background."""
    out = controller.start_download(settings, body)
    background.add_task(controller.run_download, settings, list(out.targets))
    return out


@router.post(
    "/detect",
    response_model=DetectOut,
    summary="Detect faces and plates on one image",
    description="Returns boxes only (plates also carry their four corners); nothing is blurred.",
    responses=error_responses(404, 409, 422),
)
def detect(body: DetectIn, settings: Settings = Depends(get_settings)) -> DetectOut:
    """Return the detected boxes."""
    return controller.detect(settings, body)


@router.post(
    "/preview",
    response_model=PrivacyPreviewOut,
    summary="Preview the blur on one image",
    description="Before and after images plus an overlay with the detected boxes drawn (not blurred).",
    responses=error_responses(404, 409, 422),
)
def preview(body: PreviewIn, settings: Settings = Depends(get_settings)) -> PrivacyPreviewOut:
    """Return before, after and overlay URLs."""
    return controller.preview(settings, body)
