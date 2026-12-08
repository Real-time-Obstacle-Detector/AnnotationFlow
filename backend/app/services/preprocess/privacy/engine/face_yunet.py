"""Face detection with YuNet through `cv2.FaceDetectorYN`.

YuNet is a very small anchor-free CNN detector (about 75 thousand parameters) with a
feature pyramid; it predicts a box, five landmarks and a score per location and
`FaceDetectorYN` runs the non-maximum suppression. Large images are detected on a copy
whose longest side is `detect_max_side` and the boxes are scaled back; with `tile` the
image is also cut into 2 x 2 overlapping tiles so small faces in 4K images are found.
Model: OpenCV Zoo `face_detection_yunet` (MIT). Docs: 08-privacy/models/yunet-face.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.services.preprocess.privacy.engine.tiling import merge_regions, tile_windows
from app.services.preprocess.privacy.engine.types import Region
from app.shared.types import BBox


class FaceParams(BaseModel):
    """Face detector parameters."""

    score_threshold: float = Field(default=0.6, ge=0.05, le=1.0, description="Lower finds more faces.")
    nms_threshold: float = Field(default=0.3, ge=0.05, le=1.0)
    top_k: int = Field(default=5000, ge=1, le=50000)
    detect_max_side: int = Field(default=1600, ge=320, le=8192, description="Longest side the detector sees.")
    tile: bool = Field(default=False, description="Also search 2x2 overlapping tiles (slower, finds small faces).")


class YuNetFaceDetector:
    """Wraps `cv2.FaceDetectorYN` with resizing, optional tiling and scaling back."""

    def __init__(self, model_path: Path, params: FaceParams, net: Any = None) -> None:
        self.params = params
        # `net` lets tests pass an object with `setInputSize` and `detect` instead of real weights.
        self._net = net or cv2.FaceDetectorYN.create(
            str(model_path), "", (320, 320), params.score_threshold, params.nms_threshold, params.top_k
        )

    def detect(self, image: np.ndarray) -> list[Region]:
        """Return the faces of a BGR image in its own pixel coordinates."""
        regions = self._detect_one(image, 0, 0)
        if self.params.tile:
            height, width = image.shape[:2]
            for x0, y0, x1, y1 in tile_windows(width, height):
                regions.extend(self._detect_one(image[y0:y1, x0:x1], x0, y0))
            regions = merge_regions(regions, self.params.nms_threshold)
        return regions

    def _detect_one(self, image: np.ndarray, offset_x: int, offset_y: int) -> list[Region]:
        """Detect on one (possibly cropped) image and return regions shifted by the crop offset."""
        height, width = image.shape[:2]
        if height < 8 or width < 8:
            return []
        scale = min(1.0, self.params.detect_max_side / max(height, width))
        small = (
            cv2.resize(
                image, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA
            )
            if scale < 1
            else image
        )
        self._net.setInputSize((small.shape[1], small.shape[0]))
        _status, faces = self._net.detect(small)
        if faces is None:
            return []
        found = []
        for row in faces:
            x, y, w, h = (float(v) / scale for v in row[:4])
            box = BBox(x + offset_x, y + offset_y, x + w + offset_x, y + h + offset_y)
            found.append(Region(box=box, score=float(row[-1])))
        return found
