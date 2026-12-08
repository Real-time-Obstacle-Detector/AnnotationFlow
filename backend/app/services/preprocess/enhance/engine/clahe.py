"""CLAHE: Contrast Limited Adaptive Histogram Equalization on the L channel of LAB.

The image is cut into `tile_grid x tile_grid` tiles. Each tile's histogram is equalised,
but bins above `clip_limit` are clipped and the excess is shared among all bins, which
limits noise amplification; neighbouring tiles are blended bilinearly so there are no
seams. Working on L only keeps colours from shifting.
Docs: 07-quality-enhancement/algorithms/clahe.
"""

from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.core.preprocess import OpInfo


class Params(BaseModel):
    """CLAHE parameters."""

    clip_limit: float = Field(default=2.0, ge=1.0, le=8.0, description="Histogram clip limit; high values add halos.")
    tile_grid: int = Field(default=8, ge=2, le=32, description="Tiles per side.")


def apply(image: np.ndarray, params: Params) -> np.ndarray:
    """Equalise the local contrast of a BGR image."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    equaliser = cv2.createCLAHE(clipLimit=params.clip_limit, tileGridSize=(params.tile_grid, params.tile_grid))
    return np.asarray(cv2.cvtColor(cv2.merge((equaliser.apply(lightness), a, b)), cv2.COLOR_LAB2BGR))


INFO = OpInfo("clahe", "CLAHE", "contrast", Params, "07-quality-enhancement/algorithms/clahe", cost="low")
