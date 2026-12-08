"""Gamma correction with a 256-entry lookup table.

Power-law mapping `out = 255 * (in / 255) ** (1 / gamma)`: gamma above 1 brightens
shadows, below 1 darkens. With `auto` the gamma is chosen so that the mean lightness
maps to mid grey (clamped to 0.5..2.5). Docs: 07-quality-enhancement/algorithms/gamma.
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, Field

from app.core.preprocess import OpInfo
from app.shared.cvimage import apply_gamma
from app.shared.metrics import mean_l


class Params(BaseModel):
    """Gamma parameters."""

    gamma: float = Field(default=1.2, ge=0.2, le=3.0, description="Gamma above 1 brightens.")
    auto: bool = Field(default=False, description="Pick gamma from the mean lightness (ignores `gamma`).")


def auto_gamma(image: np.ndarray) -> float:
    """Return the gamma that maps the mean lightness to 128, clamped to 0.5..2.5."""
    mean = min(max(mean_l(image) / 255.0, 1e-3), 0.999)
    return min(max(math.log(mean) / math.log(0.5), 0.5), 2.5)


def apply(image: np.ndarray, params: Params) -> np.ndarray:
    """Apply the gamma curve to a BGR image."""
    return apply_gamma(image, auto_gamma(image) if params.auto else params.gamma)


INFO = OpInfo("gamma", "Gamma", "contrast", Params, "07-quality-enhancement/algorithms/gamma", cost="very low")
