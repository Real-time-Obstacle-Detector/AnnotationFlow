"""Unsharp mask: add back a scaled copy of the detail layer.

`out = img + amount * (img - blur(img))`. Pixels whose difference to the blurred copy
is below `threshold` are left untouched so flat noise is not amplified.
Docs: 07-quality-enhancement/algorithms/unsharp-mask.
"""

from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.core.preprocess import OpInfo


class Params(BaseModel):
    """Unsharp mask parameters."""

    sigma: float = Field(default=1.0, ge=0.3, le=5.0, description="Blur radius of the detail layer.")
    amount: float = Field(default=0.6, ge=0.1, le=3.0, description="Detail gain.")
    threshold: int = Field(default=0, ge=0, le=50, description="Skip differences below this value.")


def apply(image: np.ndarray, params: Params) -> np.ndarray:
    """Sharpen a BGR image."""
    blurred = cv2.GaussianBlur(image, (0, 0), params.sigma)
    sharp = cv2.addWeighted(image, 1 + params.amount, blurred, -params.amount, 0)
    if params.threshold > 0:
        flat = cv2.absdiff(image, blurred).max(axis=2) < params.threshold
        sharp[flat] = image[flat]
    return np.asarray(sharp)


INFO = OpInfo(
    "unsharp", "Unsharp mask", "sharpen", Params, "07-quality-enhancement/algorithms/unsharp-mask", cost="low"
)
