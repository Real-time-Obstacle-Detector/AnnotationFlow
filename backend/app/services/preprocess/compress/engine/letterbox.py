"""Letterbox: fit the image inside `size x size` keeping its aspect ratio and pad the rest.

The scale is `r = min(size / h, size / w)` (`INTER_AREA` down, `INTER_LINEAR` up), then
`cv2.copyMakeBorder` adds a constant border (YOLO's 114 grey) split evenly when
`center` is on. The padding becomes part of the image, so existing boxes are moved with
`x' = x * r + pad_left`. Docs: 06-compression/algorithms/letterbox.
"""

from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.core.preprocess import OpInfo
from app.services.preprocess.compress.engine.types import CompressResult, Geometry


class Params(BaseModel):
    """Letterbox parameters."""

    size: int = Field(default=640, ge=32, le=4096, description="Output is size x size pixels.")
    pad_value: int = Field(default=114, ge=0, le=255, description="Grey level of the padding.")
    center: bool = Field(default=True, description="Split the padding evenly; off puts the image top-left.")


def apply(image: np.ndarray, params: Params) -> CompressResult:
    """Resize with aspect ratio kept and pad to a square."""
    height, width = image.shape[:2]
    ratio = min(params.size / height, params.size / width)
    new_w, new_h = max(1, round(width * ratio)), max(1, round(height * ratio))
    resized = image
    if (new_w, new_h) != (width, height):
        interpolation = cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
    pad_w, pad_h = params.size - new_w, params.size - new_h
    left = pad_w // 2 if params.center else 0
    top = pad_h // 2 if params.center else 0
    value = (params.pad_value,) * 3
    out = cv2.copyMakeBorder(resized, top, pad_h - top, left, pad_w - left, cv2.BORDER_CONSTANT, value=value)
    geometry = Geometry(new_w / width, new_h / height, float(left), float(top), params.size, params.size, "letterbox")
    return CompressResult(image=np.asarray(out), geometry=geometry)


INFO = OpInfo("letterbox", "Letterbox", "geometry", Params, "06-compression/algorithms/letterbox", cost="low")
LOSSY = True
