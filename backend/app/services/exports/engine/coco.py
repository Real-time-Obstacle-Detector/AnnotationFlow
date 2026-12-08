"""COCO instances JSON writer (docs: 13-dataset-output, section COCO).

`bbox` is `[x, y, w, h]` in absolute pixels with the origin at the top-left corner,
category ids start at 1 (YOLO id + 1) and `score` is a non-standard extra field kept
for review. `file_name` is relative to the split's `images/` folder.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from app.shared.types import Detection


@dataclass(frozen=True)
class ExportImage:
    """One image to export with its detections."""

    name: str
    width: int
    height: int
    split: str
    detections: Sequence[Detection]


def clip_box(det: Detection, width: int, height: int) -> tuple[float, float, float, float]:
    """Return `(x1, y1, x2, y2)` clipped to the image."""
    return (
        max(0.0, min(float(width), det.x1)),
        max(0.0, min(float(height), det.y1)),
        max(0.0, min(float(width), det.x2)),
        max(0.0, min(float(height), det.y2)),
    )


def build_coco(
    images: Sequence[ExportImage],
    classes: Sequence[str],
    description: str,
    include_scores: bool = True,
    created: date | None = None,
) -> dict[str, Any]:
    """Build the COCO document for one split.

    Args:
        images: Images of the split (images without detections are still listed).
        classes: Class names in YOLO id order.
        description: Text for `info.description`.
        include_scores: Keep the detector confidence as `score` on each annotation.
        created: Date for `info.date_created` (today by default).
    """
    coco_images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for image_id, image in enumerate(images, start=1):
        coco_images.append({"id": image_id, "file_name": image.name, "width": image.width, "height": image.height})
        for det in image.detections:
            x1, y1, x2, y2 = clip_box(det, image.width, image.height)
            w, h = x2 - x1, y2 - y1
            annotation: dict[str, Any] = {
                "id": len(annotations) + 1,
                "image_id": image_id,
                "category_id": det.class_id + 1,
                "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                "area": round(w * h, 2),
                "iscrowd": 0,
            }
            if include_scores:
                annotation["score"] = round(det.score, 4)
            annotations.append(annotation)
    return {
        "info": {
            "description": description,
            "version": "1",
            "date_created": (created or date.today()).isoformat(),
        },
        "licenses": [],
        "images": coco_images,
        "annotations": annotations,
        "categories": [
            {"id": index + 1, "name": name, "supercategory": "object"} for index, name in enumerate(classes)
        ],
    }


def write_coco(path: Path, document: dict[str, Any]) -> Path:
    """Write a COCO document as JSON and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    return path
