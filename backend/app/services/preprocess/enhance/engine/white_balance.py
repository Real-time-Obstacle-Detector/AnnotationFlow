"""White balance by the gray-world or white-patch assumption (numpy, no `xphoto`).

Gray world: the average colour of a scene is neutral, so each channel is scaled until
its mean equals the mean of all three (clipped pixels above 250 are ignored). White
patch: each channel is scaled so its 99th percentile becomes 255. `strength` blends the
result with the original. It fails on scenes dominated by one colour.
Docs: 07-quality-enhancement/algorithms/white-balance.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from app.core.preprocess import OpInfo


class Params(BaseModel):
    """White balance parameters."""

    method: Literal["gray_world", "white_patch"] = "gray_world"
    strength: float = Field(default=1.0, ge=0.0, le=1.0, description="0 keeps the original, 1 is full correction.")


def apply(image: np.ndarray, params: Params) -> np.ndarray:
    """Scale the B, G and R channels towards a neutral cast."""
    data = image.astype(np.float32)
    if params.method == "gray_world":
        mask = (data < 250).all(axis=2)
        sample = data[mask] if mask.any() else data.reshape(-1, 3)
        means = sample.mean(axis=0)
        gains = means.mean() / np.maximum(means, 1e-6)
    else:
        peaks = np.percentile(data.reshape(-1, 3), 99, axis=0)
        gains = 255.0 / np.maximum(peaks, 1e-6)
    balanced = np.clip(data * gains, 0, 255)
    blended = data * (1.0 - params.strength) + balanced * params.strength
    return np.asarray(np.clip(np.rint(blended), 0, 255).astype(np.uint8))


INFO = OpInfo(
    "white_balance",
    "White balance",
    "color",
    Params,
    "07-quality-enhancement/algorithms/white-balance",
    cost="very low",
)
