"""Drawn-box images (D44): a coloured rectangle per class, a `class score` label and a legend.

Colours come from a fixed 20-colour palette (AnnotationFlow teal first) and are stable
by class index; beyond 20 classes golden-ratio hues are generated. Boxes are drawn
with OpenCV on a copy of the image.
"""

from __future__ import annotations

import colorsys
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from app.shared.types import Detection

PALETTE_HEX = (
    "#00ADA3", "#2A5DB0", "#2F7D4F", "#B3261E", "#7B4FBF", "#F25914", "#D4A017", "#C2185B", "#5D6D7E", "#8BC34A",
    "#FF8A65", "#26A69A", "#3949AB", "#8D6E63", "#AB47BC", "#F9A825", "#039BE5", "#6D4C41", "#43A047", "#E91E63",
)  # fmt: skip
GOLDEN_RATIO = 0.618033988749895
JPEG_QUALITY = 90


def class_color_rgb(index: int) -> tuple[int, int, int]:
    """Return the stable `(r, g, b)` colour of a class index."""
    if index < len(PALETTE_HEX):
        value = PALETTE_HEX[index].lstrip("#")
        return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)
    hue = ((index - len(PALETTE_HEX)) * GOLDEN_RATIO) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.65, 0.9)
    return round(r * 255), round(g * 255), round(b * 255)


def class_color_hex(index: int) -> str:
    """Return the colour of a class index as `#RRGGBB`."""
    r, g, b = class_color_rgb(index)
    return f"#{r:02X}{g:02X}{b:02X}"


def draw_detections(image_bgr: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
    """Return a copy of `image_bgr` with every detection drawn.

    Rectangle thickness is `max(2, round(min(w, h) / 400))`; the label font scale
    grows with the image. The label sits above the box, or inside its top edge when
    there is no room above.
    """
    canvas = image_bgr.copy()
    height, width = canvas.shape[:2]
    short = min(width, height)
    thickness = max(2, round(short / 400))
    font_scale = max(0.45, short / 900)
    text_thickness = max(1, round(font_scale * 1.5))
    for det in detections:
        r, g, b = class_color_rgb(det.class_id)
        color = (b, g, r)  # OpenCV draws BGR
        p1 = (round(max(0.0, min(width - 1.0, det.x1))), round(max(0.0, min(height - 1.0, det.y1))))
        p2 = (round(max(0.0, min(width - 1.0, det.x2))), round(max(0.0, min(height - 1.0, det.y2))))
        cv2.rectangle(canvas, p1, p2, color, thickness)
        label = f"{det.class_name} {det.score:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness)
        box_h = text_h + baseline + 4
        top = p1[1] - box_h
        if top < 0:  # no room above the box: put the label inside its top edge
            top = p1[1]
        left = min(p1[0], max(0, width - text_w - 6))
        cv2.rectangle(canvas, (left, top), (left + text_w + 6, top + box_h), color, cv2.FILLED)
        luminance = 0.299 * r + 0.587 * g + 0.114 * b
        ink = (0, 0, 0) if luminance > 150 else (255, 255, 255)
        cv2.putText(
            canvas,
            label,
            (left + 3, top + box_h - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            ink,
            text_thickness,
            cv2.LINE_AA,
        )
    return canvas


def write_visualized(source: Path, target: Path, detections: Sequence[Detection]) -> Path:
    """Draw `detections` on the image at `source` and save a JPEG (quality 90) at `target`.

    Raises:
        ValueError: If OpenCV cannot decode the source image.
    """
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not read {source.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target), draw_detections(image, detections), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return target


def legend_markdown(classes: Sequence[str]) -> str:
    """Return `LEGEND.md`: a class to colour table."""
    lines = ["# Legend", "", "| Class | Colour |", "|---|---|"]
    lines += [f"| {name} | {class_color_hex(index)} |" for index, name in enumerate(classes)]
    return "\n".join(lines) + "\n"
