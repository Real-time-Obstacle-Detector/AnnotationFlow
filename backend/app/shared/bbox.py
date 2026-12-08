"""Pure box maths: format conversions, normalisation, clipping and area."""

from __future__ import annotations

from app.shared.types import BBox


def cxcywh_to_xyxy(cx: float, cy: float, w: float, h: float) -> BBox:
    """Convert a centre/size box to corner format."""
    return BBox(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def xyxy_to_cxcywh(box: BBox) -> tuple[float, float, float, float]:
    """Convert a corner box to `(cx, cy, w, h)`."""
    return ((box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2, box.x2 - box.x1, box.y2 - box.y1)


def clip(box: BBox, width: float, height: float) -> BBox:
    """Clip a box to the image rectangle."""
    return BBox(
        min(max(box.x1, 0.0), width),
        min(max(box.y1, 0.0), height),
        min(max(box.x2, 0.0), width),
        min(max(box.y2, 0.0), height),
    )


def area(box: BBox) -> float:
    """Return the box area (zero for degenerate boxes)."""
    return max(0.0, box.x2 - box.x1) * max(0.0, box.y2 - box.y1)


def normalize_cxcywh(box: BBox, width: int, height: int) -> tuple[float, float, float, float]:
    """Return the clipped box as normalised `(cx, cy, w, h)` in `0..1` (YOLO label geometry).

    Raises:
        ValueError: If the image size is not positive.
    """
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    cx, cy, w, h = xyxy_to_cxcywh(clip(box, width, height))
    return cx / width, cy / height, w / width, h / height


def scale(box: BBox, sx: float, sy: float) -> BBox:
    """Scale a box by independent factors."""
    return BBox(box.x1 * sx, box.y1 * sy, box.x2 * sx, box.y2 * sy)


def iou(a: BBox, b: BBox) -> float:
    """Intersection over union of two boxes (0 when either is empty)."""
    inter = area(BBox(max(a.x1, b.x1), max(a.y1, b.y1), min(a.x2, b.x2), min(a.y2, b.y2)))
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0
