"""Shared post-processing applied to every local detector's raw boxes (D26).

Runtime hosts decode tensors and run class-wise NMS (see `runtimes/wrappers/decoders`);
this module does the rest on the core side, in the same way for every runner: keep the
selected classes, drop boxes below the confidence, clip to the image and drop boxes that
are smaller than two pixels on a side.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from app.shared.bbox import clip
from app.shared.types import BBox, Detection

MIN_BOX_SIDE_PX = 2.0


@dataclass(frozen=True)
class RawDetection:
    """One box as returned by a runtime host, in pixels of the original image."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int
    name: str


def finalize(
    raw: Iterable[RawDetection],
    width: int,
    height: int,
    conf: float = 0.0,
    classes: list[str] | None = None,
) -> list[Detection]:
    """Turn raw host boxes into `Detection` rows.

    Args:
        raw: Boxes from the host.
        width: Width of the image that was sent to the host.
        height: Height of that image.
        conf: Minimum score to keep.
        classes: Class names to keep; `None` keeps all.

    Returns:
        Detections sorted by descending score.
    """
    allowed = set(classes) if classes else None
    kept: list[Detection] = []
    for box in raw:
        if allowed is not None and box.name not in allowed:
            continue
        if box.score < conf:
            continue
        clipped = clip(BBox(box.x1, box.y1, box.x2, box.y2), width, height)
        if clipped.x2 - clipped.x1 < MIN_BOX_SIDE_PX or clipped.y2 - clipped.y1 < MIN_BOX_SIDE_PX:
            continue
        kept.append(
            Detection(
                class_name=box.name,
                class_id=box.class_id,
                score=box.score,
                x1=clipped.x1,
                y1=clipped.y1,
                x2=clipped.x2,
                y2=clipped.y2,
            )
        )
    kept.sort(key=lambda det: det.score, reverse=True)
    return kept
