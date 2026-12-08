"""Rotate by 90, 180 or 270 degrees clockwise without interpolation (`cv2.rotate`).

Right-angle rotation only transposes and flips pixel indices, so there is no blur and
no black corners; 90 and 270 swap width and height. Boxes follow the same index map:
a point `(x, y)` goes to `(H - y, x)` for 90, `(W - x, H - y)` for 180 and `(y, W - x)` for 270.
Docs: 09-augmentation/ops/rotate.
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel

from app.core.preprocess import OpInfo
from app.shared.types import BBox

VARIANTS: list[str | int] = [90, 180, 270]
HINTS: dict[str, str] = {"90": "upright_models", "270": "upright_models"}
_CODES = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


class Params(BaseModel):
    """Rotation parameters."""

    angle: Literal[90, 180, 270] = 90


def label(params: Params) -> str:
    """Return the name part of the copy (`rotate-90`)."""
    return f"rotate-{params.angle}"


def apply(image: np.ndarray, params: Params, rng: np.random.Generator) -> np.ndarray:
    """Rotate a BGR image clockwise."""
    return np.asarray(cv2.rotate(image, _CODES[params.angle]))


def transform_box(box: BBox, params: Params, width: int, height: int) -> BBox:
    """Return the box after rotating a `width x height` image."""
    if params.angle == 90:
        return BBox(height - box.y2, box.x1, height - box.y1, box.x2)
    if params.angle == 180:
        return BBox(width - box.x2, height - box.y2, width - box.x1, height - box.y1)
    return BBox(box.y1, width - box.x2, box.y2, width - box.x1)


INFO = OpInfo("rotate", "Rotate", "geometry", Params, "09-augmentation/ops/rotate", hint="upright_models")
GEOMETRIC = True
