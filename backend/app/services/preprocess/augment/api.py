"""HTTP routes of the augmentation service under `/preprocess/augment`."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.core.errors import error_responses
from app.services.preprocess.augment import controller
from app.services.preprocess.augment.schemas import (
    AugmentOpsOut,
    AugmentPlanIn,
    AugmentPlanOut,
    AugmentPreviewIn,
    AugmentPreviewOut,
)

router = APIRouter(prefix="/preprocess/augment", tags=["preprocess-augment"])


@router.get(
    "/ops",
    response_model=AugmentOpsOut,
    summary="List the augmentation ops",
    description="Every op with the JSON schema of its parameters, its variants (each variant is its own copy set) "
    "and UI hints.",
)
def list_ops() -> AugmentOpsOut:
    """Return the available ops."""
    return controller.list_ops()


@router.post(
    "/ops/{op}/preview",
    response_model=AugmentPreviewOut,
    summary="Preview one augmentation op on one image",
    description="`op` is one of `flip, rotate, noise, brightness_contrast, gamma, hsv_shift, gaussian_blur, "
    "motion_blur, median_blur`. Send fixed `params` or `random` ranges plus a `seed`; the response lists the "
    "sampled parameters.",
    responses=error_responses(404, 422),
)
def preview_op(op: str, body: AugmentPreviewIn, settings: Settings = Depends(get_settings)) -> AugmentPreviewOut:
    """Return before and after URLs and the sampled parameters."""
    return controller.preview_op(settings, op, body)


@router.post(
    "/plan",
    response_model=AugmentPlanOut,
    summary="Predict the image count of an augmentation",
    description="Every op entry makes one full copy set, so `images_out = images_in x (1 + ops)`.",
    responses=error_responses(404, 422),
)
def plan(body: AugmentPlanIn, settings: Settings = Depends(get_settings)) -> AugmentPlanOut:
    """Return the predicted counts."""
    return controller.plan(settings, body)
