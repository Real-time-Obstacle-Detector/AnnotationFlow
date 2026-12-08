"""Result types of the compression algorithms and the box transform they imply."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.shared.types import BBox


class AlgorithmUnavailableError(RuntimeError):
    """The algorithm cannot run in this build (for example AVIF without libavif)."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class Geometry:
    """The affine map from original to output pixels: `x' = x * scale_x + pad_x`, `y' = y * scale_y + pad_y`.

    Resizing sets the scales and no padding; letterboxing uses one scale and the padding on the left/top.
    Labels that already exist are moved with `transform_box` so they stay on the same pixels.
    """

    scale_x: float
    scale_y: float
    pad_x: float
    pad_y: float
    width: int
    height: int
    kind: str

    def transform_box(self, box: BBox) -> BBox:
        """Return the box in output coordinates, clipped to the output image."""
        x1 = min(max(box.x1 * self.scale_x + self.pad_x, 0.0), self.width)
        x2 = min(max(box.x2 * self.scale_x + self.pad_x, 0.0), self.width)
        y1 = min(max(box.y1 * self.scale_y + self.pad_y, 0.0), self.height)
        y2 = min(max(box.y2 * self.scale_y + self.pad_y, 0.0), self.height)
        return BBox(x1, y1, x2, y2)


@dataclass
class CompressResult:
    """What one algorithm produced.

    Attributes:
        image: The pixels after the algorithm (codec algorithms return their input unchanged).
        encoded: Encoded bytes when the algorithm is a codec, else `None`.
        ext: Extension of `encoded` (for example `.jpg`), else `None`.
        geometry: The pixel map when the size changed, else `None`.
    """

    image: np.ndarray
    encoded: bytes | None = None
    ext: str | None = None
    geometry: Geometry | None = None
