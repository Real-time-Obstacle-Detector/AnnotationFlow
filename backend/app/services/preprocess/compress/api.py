"""HTTP routes of the compression service under `/preprocess/compress`."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.core.errors import error_responses
from app.services.preprocess.compress import controller
from app.services.preprocess.compress.schemas import (
    AlgoPreviewIn,
    AlgorithmsOut,
    ChainPreviewIn,
    CompressPreviewOut,
)

router = APIRouter(prefix="/preprocess/compress", tags=["preprocess-compress"])


@router.get(
    "/algorithms",
    response_model=AlgorithmsOut,
    summary="List the compression algorithms",
    description="Every algorithm with the JSON schema of its parameters and whether this OpenCV build can run it "
    "(AVIF reports `available: false` when libavif is missing).",
)
def list_algorithms() -> AlgorithmsOut:
    """Return the algorithms and codec availability."""
    return controller.list_algorithms()


@router.post(
    "/algorithms/{algo}/preview",
    response_model=CompressPreviewOut,
    summary="Preview one compression algorithm on one image",
    description="`algo` is one of `resize, letterbox, jpeg, webp, avif, png, chroma_subsampling, color_quantization`. "
    "Runs on the full-size image and reports real encoded bytes, PSNR and SSIM.",
    responses=error_responses(404, 409, 422),
)
def preview_algorithm(algo: str, body: AlgoPreviewIn, settings: Settings = Depends(get_settings)) -> CompressPreviewOut:
    """Return before and after URLs and stats."""
    return controller.preview_algorithm(settings, algo, body)


@router.post(
    "/chain/preview",
    response_model=CompressPreviewOut,
    summary="Preview a resize plus codec chain on one image",
    description="Runs the whole `compress` stage config; `stats.steps` lists the bytes after each step.",
    responses=error_responses(404, 409, 422),
)
def preview_chain(body: ChainPreviewIn, settings: Settings = Depends(get_settings)) -> CompressPreviewOut:
    """Return before and after URLs and stats for a chain."""
    return controller.preview_chain(settings, body)
