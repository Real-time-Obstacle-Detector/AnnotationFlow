"""JPEG re-encoding with `cv2.imencode('.jpg', ...)`.

JPEG converts to YCbCr, optionally subsamples chroma, splits into 8x8 blocks, applies
the DCT, divides the coefficients by a quantisation table scaled by quality (lower
quality means coarser steps and more zeros) and Huffman-codes the result.
`IMWRITE_JPEG_OPTIMIZE` builds image-specific Huffman tables (smaller, same pixels);
`IMWRITE_JPEG_PROGRESSIVE` stores several scans. Docs: 06-compression/algorithms/jpeg.
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.core.preprocess import OpInfo
from app.services.preprocess.compress.engine.capabilities import jpeg_sampling_constants
from app.services.preprocess.compress.engine.types import CompressResult
from app.shared.cvimage import encode

EXT = ".jpg"
Sampling = Literal["444", "422", "420", "411", "440"]


class Params(BaseModel):
    """JPEG parameters."""

    quality: int = Field(default=85, ge=0, le=100)
    progressive: bool = True
    optimize: bool = True
    luma_quality: int | None = Field(default=None, ge=0, le=100, description="Separate luma quality (libjpeg 7+).")
    chroma_quality: int | None = Field(default=None, ge=0, le=100, description="Separate chroma quality (libjpeg 7+).")
    sampling: Sampling | None = Field(default="420", description="Chroma subsampling; empty keeps the encoder default.")


def flags(params: Params) -> list[int]:
    """Return the `imwrite` flag list for these parameters."""
    out = [
        cv2.IMWRITE_JPEG_QUALITY,
        params.quality,
        cv2.IMWRITE_JPEG_PROGRESSIVE,
        int(params.progressive),
        cv2.IMWRITE_JPEG_OPTIMIZE,
        int(params.optimize),
    ]
    if params.luma_quality is not None:
        out += [cv2.IMWRITE_JPEG_LUMA_QUALITY, params.luma_quality]
    if params.chroma_quality is not None:
        out += [cv2.IMWRITE_JPEG_CHROMA_QUALITY, params.chroma_quality]
    constant = jpeg_sampling_constants().get(params.sampling) if params.sampling else None
    if constant is not None:
        out += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, constant]
    return out


def encode_image(image: np.ndarray, params: Params) -> bytes:
    """Encode to JPEG bytes."""
    return encode(image, EXT, flags(params))


def apply(image: np.ndarray, params: Params) -> CompressResult:
    """Encode the image as JPEG; the pixels are returned unchanged next to the bytes."""
    return CompressResult(image=image, encoded=encode_image(image, params), ext=EXT)


INFO = OpInfo("jpeg", "JPEG", "codec", Params, "06-compression/algorithms/jpeg", cost="low")
LOSSY = True
