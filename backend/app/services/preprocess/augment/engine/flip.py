"""Flip: mirror the pixel order (`cv2.flip`).

Horizontal swaps left and right, vertical swaps top and bottom. Each enabled axis is its
own copy set (add two `flip` entries to get both). Boxes are mirrored with
`x1' = W - x2`, `x2' = W - x1` (horizontal) or the same on y (vertical).
Docs: 09-augmentation/ops/flip.
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel

from app.core.preprocess import OpInfo
from app.shared.types import BBox

VARIANTS: list[str | int] = ["horizontal", "vertical"]
HINTS: dict[str, str] = {"vertical": "upright_models"}


class Params(BaseModel):
    """Flip parameters."""

    axis: Literal["horizontal", "vertical"] = "horizontal"


def label(params: Params) -> str:
    """Return the name part of the copy (`flip-h` or `flip-v`)."""
    return "flip-h" if params.axis == "horizontal" else "flip-v"


def apply(image: np.ndarray, params: Params, rng: np.random.Generator) -> np.ndarray:
    """Mirror a BGR image."""
    return np.asarray(cv2.flip(image, 1 if params.axis == "horizontal" else 0))


def transform_box(box: BBox, params: Params, width: int, height: int) -> BBox:
    """Return the box after the flip of a `width x height` image."""
    if params.axis == "horizontal":
        return BBox(width - box.x2, box.y1, width - box.x1, box.y2)
    return BBox(box.x1, height - box.y2, box.x2, height - box.y1)


INFO = OpInfo("flip", "Flip", "geometry", Params, "09-augmentation/ops/flip")
GEOMETRIC = True
