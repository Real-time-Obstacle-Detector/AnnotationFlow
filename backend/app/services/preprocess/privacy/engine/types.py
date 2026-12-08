"""Shared types of the privacy engine: a detected region and the detector protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from app.shared.types import BBox


@dataclass(frozen=True)
class Region:
    """One detected face or plate in pixels of the image that was passed to the detector.

    Attributes:
        box: Axis-aligned box (`x1, y1, x2, y2`).
        score: Detector confidence 0..1.
        quad: The four corner points for plates, else `None`.
    """

    box: BBox
    score: float
    quad: tuple[tuple[float, float], ...] | None = None


class RegionDetector(Protocol):
    """Anything that finds regions to blur in one BGR image."""

    def detect(self, image: np.ndarray) -> list[Region]:
        """Return the regions found in `image` (full resolution coordinates)."""
        ...
