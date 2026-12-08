"""AVIF encoding (AV1 intra-frame coding in a HEIF container) when OpenCV was built with libavif.

AV1 intra coding uses large variable block sizes, many directional prediction modes,
several transforms and adaptive quantisation, and supports 8, 10 and 12 bit. It usually
gives the smallest files and is slow to encode. When this build cannot encode AVIF the
algorithm reports itself unavailable instead of failing. Docs: 06-compression/algorithms/avif.
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.core.preprocess import OpInfo
from app.services.preprocess.compress.engine.capabilities import avif_available
from app.services.preprocess.compress.engine.types import AlgorithmUnavailableError, CompressResult
from app.shared.cvimage import encode

EXT = ".avif"
UNAVAILABLE_REASON = "opencv_built_without_avif"


class Params(BaseModel):
    """AVIF parameters."""

    quality: int = Field(default=70, ge=0, le=100)
    speed: int = Field(default=6, ge=0, le=10, description="0 is slowest and best, 10 is fastest.")
    depth: Literal[8, 10, 12] = 8


def flags(params: Params) -> list[int]:
    """Return the `imwrite` flag list."""
    return [
        cv2.IMWRITE_AVIF_QUALITY,
        params.quality,
        cv2.IMWRITE_AVIF_SPEED,
        params.speed,
        cv2.IMWRITE_AVIF_DEPTH,
        params.depth,
    ]


def encode_image(image: np.ndarray, params: Params) -> bytes:
    """Encode to AVIF bytes.

    Raises:
        AlgorithmUnavailableError: If this OpenCV build has no AVIF encoder.
    """
    if not avif_available():
        raise AlgorithmUnavailableError(UNAVAILABLE_REASON, "This OpenCV build cannot write AVIF (no libavif).")
    return encode(image, EXT, flags(params))


def apply(image: np.ndarray, params: Params) -> CompressResult:
    """Encode the image as AVIF."""
    return CompressResult(image=image, encoded=encode_image(image, params), ext=EXT)


def availability() -> tuple[bool, str | None]:
    """Return `(available, reason)` for the listing."""
    return (True, None) if avif_available() else (False, UNAVAILABLE_REASON)


INFO = OpInfo(
    "avif",
    "AVIF",
    "codec",
    Params,
    "06-compression/algorithms/avif",
    cost="high",
    hint="many_trainers_cannot_read_avif",
)
LOSSY = True
