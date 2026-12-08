"""Noise: gaussian, salt-and-pepper or speckle.

Gaussian adds N(0, sigma^2) per pixel and channel (sensor noise). Salt-and-pepper sets a
fraction `amount` of pixels to 0 or 255 (dead pixels, transmission errors). Speckle is
multiplicative, `img + img * N(0, (sigma / 100)^2)`, so bright areas get more noise. The
random stream is passed in so a given seed reproduces the copy.
Docs: 09-augmentation/ops/noise.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from app.core.preprocess import OpInfo

VARIANTS: list[str | int] = ["gaussian", "salt_pepper", "speckle"]


class Params(BaseModel):
    """Noise parameters."""

    kind: Literal["gaussian", "salt_pepper", "speckle"] = "gaussian"
    sigma: float = Field(default=10.0, ge=1.0, le=50.0, description="Noise strength (gaussian, speckle).")
    amount: float = Field(default=0.01, ge=0.001, le=0.1, description="Fraction of pixels hit (salt_pepper).")


def label(params: Params) -> str:
    """Return the name part of the copy."""
    return "noise"


def apply(image: np.ndarray, params: Params, rng: np.random.Generator) -> np.ndarray:
    """Add noise to a BGR image."""
    data = image.astype(np.float32)
    if params.kind == "gaussian":
        data = data + rng.normal(0.0, params.sigma, image.shape).astype(np.float32)
    elif params.kind == "speckle":
        data = data + data * rng.normal(0.0, params.sigma / 100.0, image.shape).astype(np.float32)
    else:
        out = image.copy()
        hit = rng.random(image.shape[:2]) < params.amount
        salt = rng.random(image.shape[:2]) < 0.5
        out[hit & salt] = 255
        out[hit & ~salt] = 0
        return out
    return np.asarray(np.clip(np.rint(data), 0, 255).astype(np.uint8))


INFO = OpInfo("noise", "Noise", "noise", Params, "09-augmentation/ops/noise")
