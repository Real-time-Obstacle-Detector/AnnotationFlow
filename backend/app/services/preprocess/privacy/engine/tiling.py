"""Tiling and region merging for detectors that miss small objects in large images.

`tile_windows` cuts the image into a grid of overlapping windows (2 x 2 with 10 percent
overlap by default); `merge_regions` removes the duplicates the overlap produces with
non-maximum suppression (`cv2.dnn.NMSBoxes`).
"""

from __future__ import annotations

import cv2

from app.services.preprocess.privacy.engine.types import Region


def tile_windows(width: int, height: int, grid: int = 2, overlap: float = 0.1) -> list[tuple[int, int, int, int]]:
    """Return `(x0, y0, x1, y1)` windows covering the image with the given overlap on each shared edge."""
    step_x, step_y = width / grid, height / grid
    pad_x, pad_y = step_x * overlap, step_y * overlap
    windows = []
    for row in range(grid):
        for column in range(grid):
            x0 = max(0, round(column * step_x - pad_x))
            y0 = max(0, round(row * step_y - pad_y))
            x1 = min(width, round((column + 1) * step_x + pad_x))
            y1 = min(height, round((row + 1) * step_y + pad_y))
            windows.append((x0, y0, x1, y1))
    return windows


def merge_regions(regions: list[Region], iou_threshold: float = 0.3) -> list[Region]:
    """Keep the best-scoring region of every overlapping group."""
    if len(regions) < 2:
        return list(regions)
    boxes = [[r.box.x1, r.box.y1, r.box.x2 - r.box.x1, r.box.y2 - r.box.y1] for r in regions]
    scores = [r.score for r in regions]
    kept = cv2.dnn.NMSBoxes(boxes, scores, 0.0, iou_threshold)
    return [regions[int(i)] for i in kept]
