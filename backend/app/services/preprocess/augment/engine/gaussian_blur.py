"""Gaussian blur: convolution with a Gaussian kernel to simulate defocus.

`cv2.GaussianBlur(img, (k, k), sigma)`; with `sigma = 0` OpenCV derives the sigma from
the kernel size. Docs: 09-augmentation/ops/gaussian-blur.
"""

from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel, Field, field_validator

from app.core.preprocess import OpInfo


class Params(BaseModel):
    """Gaussian blur parameters."""

    kernel: int = Field(default=5, ge=3, le=31, json_schema_extra={"step": 2}, description="Odd kernel size.")
    sigma: float = Field(default=0.0, ge=0.0, le=10.0, description="0 derives sigma from the kernel.")

    @field_validator("kernel")
    @classmethod
    def _odd(cls, value: int) -> int:
        """OpenCV needs an odd kernel."""
        if value % 2 == 0:
            raise ValueError("must be an odd number")
        return value


def label(params: Params) -> str:
    """Return the name part of the copy."""
    return "gaussian-blur"


def apply(image: np.ndarray, params: Params, rng: np.random.Generator) -> np.ndarray:
    """Blur a BGR image."""
    return np.asarray(cv2.GaussianBlur(image, (params.kernel, params.kernel), params.sigma))


INFO = OpInfo("gaussian_blur", "Gaussian blur", "blur", Params, "09-augmentation/ops/gaussian-blur")
