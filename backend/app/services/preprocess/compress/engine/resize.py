"""Resize so the longest side is at most `max_side` (aspect kept), by scale factor, or to an exact size.

Downscaling uses `cv2.INTER_AREA`: every output pixel is the area-weighted mean of the
input pixels it covers, which acts as an anti-aliasing low-pass filter and avoids the
moire and jagged edges that skipping pixels creates. Upscaling (only when asked) uses
`INTER_CUBIC`. Docs: 06-compression/algorithms/resize.
"""

from __future__ import annotations

from typing import Literal, Self

import cv2
import numpy as np
from pydantic import BaseModel, Field, model_validator

from app.core.preprocess import OpInfo
from app.services.preprocess.compress.engine.types import CompressResult, Geometry


class Params(BaseModel):
    """Resize parameters; which fields apply depends on `mode`."""

    mode: Literal["max_side", "scale", "exact"] = "max_side"
    max_side: int = Field(default=1280, ge=64, le=8192, description="Longest side in pixels (mode max_side).")
    upscale: bool = Field(default=False, description="Allow enlarging small images (mode max_side).")
    factor: float = Field(default=0.5, ge=0.1, le=1.0, description="Scale factor (mode scale).")
    width: int | None = Field(default=None, ge=1, le=16384, description="Target width (mode exact; stretches).")
    height: int | None = Field(default=None, ge=1, le=16384, description="Target height (mode exact; stretches).")

    @model_validator(mode="after")
    def _exact_needs_both_sides(self) -> Self:
        """`exact` needs a width and a height."""
        if self.mode == "exact" and (self.width is None or self.height is None):
            raise ValueError("mode 'exact' needs width and height")
        return self


def target_size(width: int, height: int, params: Params) -> tuple[int, int]:
    """Return the output `(width, height)` for an input size."""
    if params.mode == "scale":
        factor = params.factor
    elif params.mode == "exact":
        assert params.width is not None and params.height is not None
        return params.width, params.height
    else:
        factor = params.max_side / max(width, height)
        if factor >= 1 and not params.upscale:
            return width, height
    return max(1, round(width * factor)), max(1, round(height * factor))


def apply(image: np.ndarray, params: Params) -> CompressResult:
    """Resize a BGR image; the result carries the pixel map for existing boxes."""
    height, width = image.shape[:2]
    new_w, new_h = target_size(width, height, params)
    if (new_w, new_h) == (width, height):
        return CompressResult(image=image)
    interpolation = cv2.INTER_AREA if new_w * new_h < width * height else cv2.INTER_CUBIC
    out = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
    geometry = Geometry(new_w / width, new_h / height, 0.0, 0.0, new_w, new_h, "resize")
    return CompressResult(image=np.asarray(out), geometry=geometry)


INFO = OpInfo("resize", "Resize", "geometry", Params, "06-compression/algorithms/resize", cost="low")
LOSSY = True
