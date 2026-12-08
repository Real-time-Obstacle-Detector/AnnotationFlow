"""Median blur: each pixel becomes the median of its k x k neighbourhood (`cv2.medianBlur`).

Removes salt-and-pepper noise and smears fine texture. Docs: 09-augmentation/ops/median-blur.
"""

from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel, Field, field_validator

from app.core.preprocess import OpInfo


class Params(BaseModel):
    """Median blur parameters."""

    kernel: int = Field(default=5, ge=3, le=15, json_schema_extra={"step": 2}, description="Odd kernel size.")

    @field_validator("kernel")
    @classmethod
    def _odd(cls, value: int) -> int:
        """OpenCV needs an odd kernel."""
        if value % 2 == 0:
            raise ValueError("must be an odd number")
        return value


def label(params: Params) -> str:
    """Return the name part of the copy."""
    return "median-blur"


def apply(image: np.ndarray, params: Params, rng: np.random.Generator) -> np.ndarray:
    """Median-filter a BGR image."""
    return np.asarray(cv2.medianBlur(image, params.kernel))


INFO = OpInfo("median_blur", "Median blur", "blur", Params, "09-augmentation/ops/median-blur")
