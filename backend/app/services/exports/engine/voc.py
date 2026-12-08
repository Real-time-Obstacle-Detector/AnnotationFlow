"""Pascal VOC XML writer (docs: 13-dataset-output, section Pascal VOC).

Coordinates are integer pixels. With `one_based` (the classic VOC convention and the
default) `xmin = round(x1) + 1` and `xmax = round(x2)`. `truncated` is 1 when the box
touches the image border within one pixel.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path

from app.services.exports.engine.coco import ExportImage, clip_box
from app.shared.types import Detection


def voc_box(det: Detection, width: int, height: int, one_based: bool) -> tuple[int, int, int, int]:
    """Return integer `(xmin, ymin, xmax, ymax)` for a detection, kept inside the image."""
    x1, y1, x2, y2 = clip_box(det, width, height)
    offset = 1 if one_based else 0
    xmin, ymin = round(x1) + offset, round(y1) + offset
    xmax, ymax = round(x2), round(y2)
    if one_based:
        xmin, ymin = min(xmin, width), min(ymin, height)
        xmax, ymax = max(xmax, xmin), max(ymax, ymin)
    return xmin, ymin, xmax, ymax


def touches_border(det: Detection, width: int, height: int) -> bool:
    """Return whether the box is within one pixel of any image border."""
    return det.x1 <= 1 or det.y1 <= 1 or det.x2 >= width - 1 or det.y2 >= height - 1


def build_voc(image: ExportImage, one_based: bool = True) -> ET.Element:
    """Build the `<annotation>` element for one image."""
    root = ET.Element("annotation")
    ET.SubElement(root, "folder").text = image.split
    ET.SubElement(root, "filename").text = image.name
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(image.width)
    ET.SubElement(size, "height").text = str(image.height)
    ET.SubElement(size, "depth").text = "3"
    ET.SubElement(root, "segmented").text = "0"
    for det in image.detections:
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = det.class_name
        ET.SubElement(obj, "pose").text = "Unspecified"
        ET.SubElement(obj, "truncated").text = "1" if touches_border(det, image.width, image.height) else "0"
        ET.SubElement(obj, "difficult").text = "0"
        box = ET.SubElement(obj, "bndbox")
        for tag, value in zip(
            ("xmin", "ymin", "xmax", "ymax"), voc_box(det, image.width, image.height, one_based), strict=True
        ):
            ET.SubElement(box, tag).text = str(value)
    return root


def write_voc(directory: Path, images: Sequence[ExportImage], one_based: bool = True) -> list[Path]:
    """Write one `<image stem>.xml` per image into `directory` and return the paths."""
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for image in images:
        root = build_voc(image, one_based)
        ET.indent(root)
        path = directory / f"{Path(image.name).stem}.xml"
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=False)
        written.append(path)
    return written
