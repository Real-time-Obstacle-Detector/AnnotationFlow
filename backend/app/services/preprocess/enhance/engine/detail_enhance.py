"""Detail enhancement (`cv2.detailEnhance`).

An edge-preserving domain-transform filter separates a smooth base layer from the
detail layer; detail is amplified and recombined. `sigma_s` is the spatial extent and
`sigma_r` how strongly edges are preserved. Strong values look stylised.
Docs: 07-quality-enhancement/algorithms/detail-enhance.
"""

from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.core.preprocess import OpInfo


class Params(BaseModel):
    """Detail enhancement parameters."""

    sigma_s: float = Field(default=10.0, ge=0.0, le=200.0)
    sigma_r: float = Field(default=0.15, ge=0.0, le=1.0)


def apply(image: np.ndarray, params: Params) -> np.ndarray:
    """Boost local detail of a BGR image."""
    return np.asarray(cv2.detailEnhance(image, sigma_s=params.sigma_s, sigma_r=params.sigma_r))


INFO = OpInfo(
    "detail_enhance",
    "Detail enhance",
    "sharpen",
    Params,
    "07-quality-enhancement/algorithms/detail-enhance",
    cost="medium",
)
