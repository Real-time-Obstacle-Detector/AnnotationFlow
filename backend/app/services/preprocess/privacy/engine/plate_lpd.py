"""Licence-plate detection with LPD-YuNet through `cv2.dnn`.

Port of the decoding in OpenCV Zoo `models/license_plate_detection_yunet/lpd_yunet.py`
(Apache-2.0, contributed by watrix.ai). The network has three heads, `loc`, `conf` and
`iou`, evaluated on a fixed grid of prior boxes (min sizes 10..256 px at strides 8, 16,
32 and 64); each prior regresses four corner points, and the score is
`sqrt(class_score * iou_score)`. Corners are decoded as
`(prior_center + loc * 0.1 * prior_size) * input_size`, then non-maximum suppression runs on the
bounding rectangles (the zoo demo passes the first four numbers of each row, which are
corner coordinates, not a rectangle; this port uses the real bounding rectangle).
The image is resized to a network input size close to `detect_max_side` (multiples of 64);
if the model rejects that size it falls back to the zoo's 320 x 240.
Docs: 08-privacy/models/lpd-yunet-plate.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.services.preprocess.privacy.engine.types import Region
from app.shared.types import BBox

MIN_SIZES = [[10, 16, 24], [32, 48], [64, 96], [128, 192, 256]]
STEPS = [8, 16, 32, 64]
VARIANCE = 0.1
OUTPUT_NAMES = ["loc", "conf", "iou"]
FALLBACK_SIZE = (320, 240)
KEEP_TOP_K = 750


class PlateParams(BaseModel):
    """Plate detector parameters."""

    score_threshold: float = Field(default=0.8, ge=0.05, le=1.0, description="Lower finds more plates.")
    nms_threshold: float = Field(default=0.3, ge=0.05, le=1.0)
    top_k: int = Field(default=1000, ge=1, le=50000)
    detect_max_side: int = Field(default=1280, ge=320, le=4096, description="Longest side of the network input.")


def generate_priors(width: int, height: int) -> np.ndarray:
    """Return the prior boxes `(cx, cy, w, h)` (normalised) for a network input size."""
    fm2 = [int(int((height + 1) / 2) / 2), int(int((width + 1) / 2) / 2)]
    fm3 = [fm2[0] // 2, fm2[1] // 2]
    fm4 = [fm3[0] // 2, fm3[1] // 2]
    fm5 = [fm4[0] // 2, fm4[1] // 2]
    fm6 = [fm5[0] // 2, fm5[1] // 2]
    priors: list[list[float]] = []
    for level, size in enumerate([fm3, fm4, fm5, fm6]):
        for row, column in product(range(size[0]), range(size[1])):
            for min_size in MIN_SIZES[level]:
                priors.append(
                    [
                        (column + 0.5) * STEPS[level] / width,
                        (row + 0.5) * STEPS[level] / height,
                        min_size / width,
                        min_size / height,
                    ]
                )
    return np.array(priors, dtype=np.float32)


def decode(
    loc: np.ndarray, conf: np.ndarray, iou: np.ndarray, priors: np.ndarray, input_size: tuple[int, int]
) -> np.ndarray:
    """Decode the three heads into rows `[x1, y1, x2, y2, x3, y3, x4, y4, score]` in input pixels."""
    iou_scores = np.clip(iou[:, 0], 0.0, 1.0)
    scores = np.sqrt(conf[:, 1] * iou_scores)[:, None]
    scale = np.array(input_size, dtype=np.float32)
    corners = np.hstack(
        [(priors[:, 0:2] + loc[:, start : start + 2] * VARIANCE * priors[:, 2:4]) * scale for start in (4, 6, 10, 12)]
    )
    return np.asarray(np.hstack((corners, scores)))


def select(dets: np.ndarray, params: PlateParams) -> np.ndarray:
    """Threshold and suppress duplicates; returns the kept rows sorted by the NMS."""
    if len(dets) == 0:
        return dets
    xs, ys = dets[:, 0:8:2], dets[:, 1:8:2]
    x0, y0 = xs.min(axis=1), ys.min(axis=1)
    boxes = np.stack([x0, y0, xs.max(axis=1) - x0, ys.max(axis=1) - y0], axis=1)
    kept = cv2.dnn.NMSBoxes(
        boxes.tolist(), dets[:, -1].tolist(), params.score_threshold, params.nms_threshold, 1.0, params.top_k
    )
    if len(kept) == 0:
        return np.empty((0, 9), dtype=np.float32)
    return np.asarray(dets[np.array(kept).reshape(-1)][:KEEP_TOP_K])


class LpdPlateDetector:
    """Wraps the ONNX network with resizing, prior generation and decoding."""

    def __init__(self, model_path: Path, params: PlateParams, net: Any = None) -> None:
        self.params = params
        # `net` lets tests pass an object with `setInput` and `forward` instead of real weights.
        self._net = net or cv2.dnn.readNet(str(model_path))
        self._priors: dict[tuple[int, int], np.ndarray] = {}

    def _input_size(self, width: int, height: int) -> tuple[int, int]:
        """Pick a network input size with the image's aspect and multiples of 64."""
        scale = self.params.detect_max_side / max(width, height)
        return max(64, round(width * scale / 64) * 64), max(64, round(height * scale / 64) * 64)

    def _forward(self, image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """Run the network at `size` and return decoded rows in that size's pixels."""
        resized = cv2.resize(
            image, size, interpolation=cv2.INTER_AREA if size[0] < image.shape[1] else cv2.INTER_LINEAR
        )
        self._net.setInput(cv2.dnn.blobFromImage(resized))
        loc, conf, iou = self._net.forward(OUTPUT_NAMES)
        priors = self._priors.setdefault(size, generate_priors(*size))
        if len(priors) != len(loc):
            raise ValueError(f"prior count {len(priors)} does not match output rows {len(loc)} at {size}")
        return decode(np.asarray(loc), np.asarray(conf), np.asarray(iou), priors, size)

    def detect(self, image: np.ndarray) -> list[Region]:
        """Return the plates of a BGR image in its own pixel coordinates."""
        height, width = image.shape[:2]
        size = self._input_size(width, height)
        try:
            dets = self._forward(image, size)
        except (cv2.error, ValueError):
            size = FALLBACK_SIZE
            dets = self._forward(image, size)
        found = []
        for row in select(dets, self.params):
            points = [(float(row[i]) * width / size[0], float(row[i + 1]) * height / size[1]) for i in range(0, 8, 2)]
            xs, ys = [p[0] for p in points], [p[1] for p in points]
            found.append(Region(box=BBox(min(xs), min(ys), max(xs), max(ys)), score=float(row[8]), quad=tuple(points)))
        return found
