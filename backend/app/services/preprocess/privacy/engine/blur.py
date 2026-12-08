"""Gaussian blur of detected regions (D38).

Each box is grown by `margin` (a fraction of its own width and height on every side),
clipped to the image, and the pixels inside are replaced by a Gaussian-blurred copy. The
kernel is about half the longer box side times `strength` (odd, at least 15) with
sigma = kernel / 3, so detail is gone at any zoom; `passes` repeats it. Only the pixels
inside the grown box change, and the blur is computed from the box content alone, so no
colour leaks in from outside.
"""

from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.shared.types import BBox

MIN_KERNEL = 15


class BlurParams(BaseModel):
    """Blur parameters."""

    strength: float = Field(default=1.0, ge=0.1, le=3.0, description="Scales the kernel; higher is stronger.")
    margin: float = Field(default=0.15, ge=0.0, le=1.0, description="Grow each box by this fraction per side.")
    passes: int = Field(default=2, ge=1, le=4, description="Blur passes.")


def expand_box(box: BBox, margin: float, width: int, height: int) -> tuple[int, int, int, int]:
    """Return the box grown by `margin` per side, as integer pixels clipped to the image."""
    grow_x, grow_y = (box.x2 - box.x1) * margin, (box.y2 - box.y1) * margin
    x1 = max(0, int(np.floor(box.x1 - grow_x)))
    y1 = max(0, int(np.floor(box.y1 - grow_y)))
    x2 = min(width, int(np.ceil(box.x2 + grow_x)))
    y2 = min(height, int(np.ceil(box.y2 + grow_y)))
    return x1, y1, x2, y2


def kernel_size(box_width: int, box_height: int, strength: float) -> int:
    """Return the odd Gaussian kernel size for a box."""
    kernel = int(max(box_width, box_height) * 0.5 * strength) | 1
    return max(kernel, MIN_KERNEL)


def blur_regions(
    image: np.ndarray, boxes: list[BBox], params: BlurParams
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Return a copy of `image` with every box blurred, and the grown pixel boxes that were used."""
    out = image.copy()
    height, width = image.shape[:2]
    used = []
    for box in boxes:
        x1, y1, x2, y2 = expand_box(box, params.margin, width, height)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        size = kernel_size(x2 - x1, y2 - y1, params.strength)
        roi = out[y1:y2, x1:x2]
        for _ in range(params.passes):
            roi = cv2.GaussianBlur(roi, (size, size), size / 3.0)
        out[y1:y2, x1:x2] = roi
        used.append((x1, y1, x2, y2))
    return out, used
