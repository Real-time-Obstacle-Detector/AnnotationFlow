"""HTTP routes of the enhancement service under `/preprocess/enhance`."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.core.errors import error_responses
from app.services.preprocess.enhance import controller
from app.services.preprocess.enhance.schemas import ChainPreviewIn, EnhanceOpsOut, EnhancePreviewOut, OpPreviewIn

router = APIRouter(prefix="/preprocess/enhance", tags=["preprocess-enhance"])


@router.get(
    "/ops",
    response_model=EnhanceOpsOut,
    summary="List the enhancement ops",
    description="Every op with the JSON schema of its parameters (defaults and ranges), in suggested chain order.",
)
def list_ops() -> EnhanceOpsOut:
    """Return the available ops."""
    return controller.list_ops()


@router.post(
    "/ops/{op}/preview",
    response_model=EnhancePreviewOut,
    summary="Preview one enhancement op on one image",
    description="`op` is one of `white_balance, gamma, clahe, denoise_nlm, bilateral, unsharp, detail_enhance`. "
    "Processing uses at most 1600 px on the long side; the stats compare mean lightness, contrast, PSNR and SSIM.",
    responses=error_responses(404, 422),
)
def preview_op(op: str, body: OpPreviewIn, settings: Settings = Depends(get_settings)) -> EnhancePreviewOut:
    """Return before and after URLs and stats."""
    return controller.preview_op(settings, op, body)


@router.post(
    "/chain/preview",
    response_model=EnhancePreviewOut,
    summary="Preview an ordered chain of ops on one image",
    description="Same response as the single-op preview; `stats.steps` lists each step and `stats.skipped` is true "
    "when `auto.only_if_dark` left a bright image untouched.",
    responses=error_responses(404, 422),
)
def preview_chain(body: ChainPreviewIn, settings: Settings = Depends(get_settings)) -> EnhancePreviewOut:
    """Return before and after URLs and stats for a chain."""
    return controller.preview_chain(settings, body)
