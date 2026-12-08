"""WebP encoding (`cv2.imencode('.webp', ...)`), lossy or lossless.

Lossy WebP predicts each macroblock from its neighbours, transforms the residual with a
small DCT-like transform, quantises it by quality and arithmetic-codes it, which beats
JPEG's Huffman coding at the same quality. Lossless uses prediction, a colour cache and
LZ77-style references. In OpenCV a quality above 100 selects lossless.
Docs: 06-compression/algorithms/webp.
"""

from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.core.preprocess import OpInfo
from app.services.preprocess.compress.engine.types import CompressResult
from app.shared.cvimage import encode

EXT = ".webp"


class Params(BaseModel):
    """WebP parameters."""

    quality: int = Field(default=80, ge=1, le=100)
    lossless: bool = False


def flags(params: Params) -> list[int]:
    """Return the `imwrite` flag list (quality 101 means lossless in OpenCV)."""
    return [cv2.IMWRITE_WEBP_QUALITY, 101 if params.lossless else params.quality]


def encode_image(image: np.ndarray, params: Params) -> bytes:
    """Encode to WebP bytes."""
    return encode(image, EXT, flags(params))


def apply(image: np.ndarray, params: Params) -> CompressResult:
    """Encode the image as WebP."""
    return CompressResult(image=image, encoded=encode_image(image, params), ext=EXT)


INFO = OpInfo("webp", "WebP", "codec", Params, "06-compression/algorithms/webp", cost="low")
LOSSY = True
