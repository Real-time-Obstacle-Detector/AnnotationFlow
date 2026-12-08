"""Colour quantisation: reduce the number of distinct colours.

`kmeans` clusters the pixels of a copy shrunk to at most 256 px (`cv2.kmeans` with
k-means++ seeding and a fixed RNG seed) and maps every pixel of the full image to its
nearest centre. `bit_depth` keeps only the top `bits` bits per channel (posterisation).
It helps PNG a lot; for JPEG and WebP it usually grows the file and adds banding.
Docs: 06-compression/algorithms/color-quantization.
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.core.preprocess import OpInfo
from app.services.preprocess.compress.engine.types import CompressResult

CHUNK_PIXELS = 262_144
SAMPLE_SIDE = 256


class Params(BaseModel):
    """Quantisation parameters."""

    method: Literal["kmeans", "bit_depth"] = "kmeans"
    k: int = Field(default=64, ge=2, le=256, description="Palette size (kmeans).")
    bits: int = Field(default=5, ge=1, le=7, description="Bits kept per channel (bit_depth).")
    seed: int = Field(default=42, description="RNG seed so a re-run gives the same palette.")


def _nearest_palette(pixels: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Map every pixel to its nearest centre, in chunks to bound memory."""
    out = np.empty_like(pixels)
    center_sq = (centers**2).sum(axis=1)
    for start in range(0, len(pixels), CHUNK_PIXELS):
        chunk = pixels[start : start + CHUNK_PIXELS]
        distance = center_sq[None, :] - 2.0 * chunk @ centers.T  # the |pixel|^2 term is constant per row
        out[start : start + CHUNK_PIXELS] = centers[distance.argmin(axis=1)]
    return out


def quantize(image: np.ndarray, params: Params) -> np.ndarray:
    """Return the quantised BGR image."""
    if params.method == "bit_depth":
        mask = (0xFF << (8 - params.bits)) & 0xFF
        return np.asarray(image & np.uint8(mask))
    height, width = image.shape[:2]
    factor = min(1.0, SAMPLE_SIDE / max(height, width))
    small = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA) if factor < 1 else image
    samples = small.reshape(-1, 3).astype(np.float32)
    k = min(params.k, len(samples))
    cv2.setRNGSeed(params.seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _compactness, _labels, centers = cv2.kmeans(samples, k, np.empty(0, np.int32), criteria, 3, cv2.KMEANS_PP_CENTERS)
    mapped = _nearest_palette(image.reshape(-1, 3).astype(np.float32), centers.astype(np.float32))
    return np.asarray(np.clip(np.rint(mapped), 0, 255).astype(np.uint8).reshape(image.shape))


def apply(image: np.ndarray, params: Params) -> CompressResult:
    """Quantise a BGR image (no encoding)."""
    return CompressResult(image=quantize(image, params))


INFO = OpInfo(
    "color_quantization", "Colour quantisation", "color", Params, "06-compression/algorithms/color-quantization"
)
LOSSY = True
