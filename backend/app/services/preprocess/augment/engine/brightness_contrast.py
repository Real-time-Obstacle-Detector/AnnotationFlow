"""Brightness and contrast: the linear map `out = alpha * in + beta` with saturation.

Computed in float and clipped to 0..255; `cv2.convertScaleAbs` would take the absolute
value of negative results and flip dark pixels bright, so it is not used.
Docs: 09-augmentation/ops/brightness-contrast.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from app.core.preprocess import OpInfo


class Params(BaseModel):
    """Brightness and contrast parameters."""

    alpha: float = Field(default=1.2, ge=0.5, le=2.0, description="Contrast gain.")
    beta: float = Field(default=20.0, ge=-100.0, le=100.0, description="Brightness offset.")


def label(params: Params) -> str:
    """Return the name part of the copy."""
    return "brightness-contrast"


def apply(image: np.ndarray, params: Params, rng: np.random.Generator) -> np.ndarray:
    """Scale and shift every channel."""
    out = image.astype(np.float32) * params.alpha + params.beta
    return np.asarray(np.clip(np.rint(out), 0, 255).astype(np.uint8))


INFO = OpInfo(
    "brightness_contrast", "Brightness and contrast", "photometric", Params, "09-augmentation/ops/brightness-contrast"
)
