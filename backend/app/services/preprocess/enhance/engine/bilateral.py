"""Bilateral filter: edge-preserving smoothing (`cv2.bilateralFilter`).

A Gaussian blur whose neighbour weights also depend on colour difference
(`sigma_color`), so pixels across an edge barely mix: flat areas are smoothed and edges
stay sharp. Faster than non-local means, weaker on heavy noise, and large sigmas give a
plastic look. Docs: 07-quality-enhancement/algorithms/bilateral.
"""

from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel, Field, field_validator

from app.core.preprocess import OpInfo


class Params(BaseModel):
    """Bilateral filter parameters."""

    d: int = Field(default=9, ge=-1, le=15, description="Neighbourhood diameter; -1 derives it from sigma_space.")
    sigma_color: float = Field(default=75.0, ge=10.0, le=150.0)
    sigma_space: float = Field(default=75.0, ge=10.0, le=150.0)

    @field_validator("d")
    @classmethod
    def _diameter(cls, value: int) -> int:
        """Allow -1 or a diameter of at least 5."""
        if value != -1 and value < 5:
            raise ValueError("must be -1 or between 5 and 15")
        return value


def apply(image: np.ndarray, params: Params) -> np.ndarray:
    """Smooth a BGR image while keeping edges."""
    return np.asarray(cv2.bilateralFilter(image, params.d, params.sigma_color, params.sigma_space))


INFO = OpInfo(
    "bilateral", "Bilateral filter", "denoise", Params, "07-quality-enhancement/algorithms/bilateral", cost="medium"
)
