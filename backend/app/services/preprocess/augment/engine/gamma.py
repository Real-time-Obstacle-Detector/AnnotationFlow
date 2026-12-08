"""Gamma: a darker or brighter copy through a 256-entry lookup table.

The same curve as the enhancement gamma op (`out = 255 * (in / 255) ** (1 / gamma)`), here
used to make an extra copy instead of fixing the original. Default 0.7 makes a darker copy.
Docs: 09-augmentation/ops/gamma.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from app.core.preprocess import OpInfo
from app.shared.cvimage import apply_gamma


class Params(BaseModel):
    """Gamma parameters."""

    gamma: float = Field(default=0.7, ge=0.3, le=2.5, description="Below 1 darkens, above 1 brightens.")


def label(params: Params) -> str:
    """Return the name part of the copy."""
    return "gamma"


def apply(image: np.ndarray, params: Params, rng: np.random.Generator) -> np.ndarray:
    """Apply the gamma curve."""
    return apply_gamma(image, params.gamma)


INFO = OpInfo("gamma", "Gamma", "photometric", Params, "09-augmentation/ops/gamma")
