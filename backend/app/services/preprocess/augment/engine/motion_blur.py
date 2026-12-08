"""Motion blur: convolve with a line kernel of a given length and angle.

Simulates camera shake or walking motion (relevant for phone cameras). A kernel with one
bright row is rotated by `angle` with `cv2.warpAffine`, normalised to sum 1 and applied
with `cv2.filter2D`. Docs: 09-augmentation/ops/motion-blur.
"""

from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.core.preprocess import OpInfo


class Params(BaseModel):
    """Motion blur parameters."""

    length: int = Field(default=9, ge=3, le=41, description="Blur length in pixels.")
    angle: float = Field(default=0.0, ge=0.0, le=180.0, description="Direction in degrees; 0 is horizontal.")


def label(params: Params) -> str:
    """Return the name part of the copy."""
    return "motion-blur"


def kernel(params: Params) -> np.ndarray:
    """Return the normalised line kernel."""
    size = params.length
    line = np.zeros((size, size), np.float32)
    line[size // 2, :] = 1.0
    matrix = cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), params.angle, 1.0)
    rotated = cv2.warpAffine(line, matrix, (size, size))
    total = float(rotated.sum())
    return np.asarray(rotated / total if total > 0 else line / line.sum())


def apply(image: np.ndarray, params: Params, rng: np.random.Generator) -> np.ndarray:
    """Blur a BGR image along a line."""
    return np.asarray(cv2.filter2D(image, -1, kernel(params)))


INFO = OpInfo("motion_blur", "Motion blur", "blur", Params, "09-augmentation/ops/motion-blur")
