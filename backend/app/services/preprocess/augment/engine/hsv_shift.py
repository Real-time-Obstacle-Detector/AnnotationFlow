"""HSV shift: change hue, saturation and value to mimic other lighting or cameras.

The image is converted to HSV (OpenCV hue is 0..179, two degrees per unit), the shifts
are added (hue wraps around, saturation and value are clipped) and the result is
converted back. Docs: 09-augmentation/ops/hsv-shift.
"""

from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.core.preprocess import OpInfo


class Params(BaseModel):
    """HSV shift parameters (integers)."""

    hue: int = Field(default=0, ge=-90, le=90, description="Hue shift in OpenCV units (2 degrees each).")
    saturation: int = Field(default=20, ge=-255, le=255)
    value: int = Field(default=0, ge=-255, le=255)


def label(params: Params) -> str:
    """Return the name part of the copy."""
    return "hsv-shift"


def apply(image: np.ndarray, params: Params, rng: np.random.Generator) -> np.ndarray:
    """Shift hue, saturation and value of a BGR image."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + params.hue) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] + params.saturation, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] + params.value, 0, 255)
    return np.asarray(cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR))


INFO = OpInfo("hsv_shift", "HSV shift", "photometric", Params, "09-augmentation/ops/hsv-shift")
