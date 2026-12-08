"""COCO, VOC, drawn boxes and the dataset README (OUT-02 .. OUT-05)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from pycocotools.coco import COCO

from app.services.exports.engine import coco, voc
from app.services.exports.engine.coco import ExportImage
from app.services.exports.engine.readme import DatasetMeta, render_readme
from app.shared import visualize
from app.shared.types import Detection

SNAPSHOTS = Path(__file__).parent / "snapshots"


def det(name: str, class_id: int, x1: float, y1: float, x2: float, y2: float, score: float = 0.9) -> Detection:
    """A detection."""
    return Detection(class_name=name, class_id=class_id, score=score, x1=x1, y1=y1, x2=x2, y2=y2)


IMAGES = [
    ExportImage(
        "a.jpg", 200, 100, "train", [det("Person", 0, 10, 20, 60, 90), det("Car", 1, 100.4, 30.6, 199.5, 99.9, 0.55)]
    ),
    ExportImage("b.jpg", 200, 100, "train", []),
]


def test_coco_document_loads_in_pycocotools(tmp_path: Path) -> None:
    """The file is valid COCO: pycocotools reads images, annotations and categories."""
    document = coco.build_coco(IMAGES, ["Person", "Car"], "test", created=date(2026, 12, 7))
    path = coco.write_coco(tmp_path / "annotations" / "instances_train.json", document)
    api = COCO(str(path))
    assert sorted(api.getImgIds()) == [1, 2] and len(api.getAnnIds()) == 2
    assert {c["id"]: c["name"] for c in api.loadCats(api.getCatIds())} == {1: "Person", 2: "Car"}
    first = api.loadAnns(api.getAnnIds(imgIds=[1]))
    assert first[0]["bbox"] == [10.0, 20.0, 50.0, 70.0] and first[0]["area"] == 3500.0 and first[0]["category_id"] == 1
    assert first[0]["iscrowd"] == 0 and first[0]["score"] == 0.9
    assert api.getAnnIds(imgIds=[2]) == []  # image without boxes is still listed
    assert document["info"]["date_created"] == "2026-12-07"
    assert api.imgs[1]["file_name"] == "a.jpg"


def test_coco_scores_are_optional_and_boxes_clipped() -> None:
    """`include_scores=False` drops `score`; boxes outside the image are clipped."""
    image = ExportImage("c.jpg", 100, 100, "valid", [det("X", 0, -5, -5, 120, 50)])
    annotation = coco.build_coco([image], ["X"], "t", include_scores=False)["annotations"][0]
    assert "score" not in annotation and annotation["bbox"] == [0.0, 0.0, 100.0, 50.0]


def test_voc_one_based_and_truncated() -> None:
    """Classic VOC adds one to the minimum corner; boxes touching the border are truncated."""
    root = voc.build_voc(IMAGES[0], one_based=True)
    assert root.findtext("folder") == "train" and root.findtext("filename") == "a.jpg"
    assert [root.findtext(f"size/{tag}") for tag in ("width", "height", "depth")] == ["200", "100", "3"]
    person, car = root.findall("object")
    assert [person.findtext(f"bndbox/{t}") for t in ("xmin", "ymin", "xmax", "ymax")] == ["11", "21", "60", "90"]
    assert (person.findtext("truncated"), car.findtext("truncated")) == ("0", "1")
    assert [car.findtext(f"bndbox/{t}") for t in ("xmin", "ymin", "xmax", "ymax")] == ["101", "32", "200", "100"]


def test_voc_zero_based_and_empty_image(tmp_path: Path) -> None:
    """`one_based=False` keeps raw rounded pixels; an image without boxes has no `<object>`."""
    paths = voc.write_voc(tmp_path / "voc" / "train", IMAGES, one_based=False)
    assert [p.name for p in paths] == ["a.xml", "b.xml"]
    tree = ET.parse(paths[0]).getroot()
    assert [tree.find("object/bndbox/" + t).text for t in ("xmin", "ymin", "xmax", "ymax")] == ["10", "20", "60", "90"]  # type: ignore[union-attr]
    assert ET.parse(paths[1]).getroot().findall("object") == []


def test_palette_is_stable_and_extends_beyond_twenty() -> None:
    """The first colour is Walksentry orange, colours repeat per index and never collide for 40 classes."""
    assert visualize.class_color_hex(0) == "#F25914"
    colors = [visualize.class_color_rgb(i) for i in range(40)]
    assert colors == [visualize.class_color_rgb(i) for i in range(40)] and len(set(colors)) == 40


def test_golden_image_box_edge_has_the_class_colour() -> None:
    """Pixels on the rectangle outline have the class colour (BGR), the interior stays black."""
    canvas = np.zeros((200, 300, 3), dtype=np.uint8)
    drawn = visualize.draw_detections(canvas, [det("Person", 0, 100, 100, 200, 180)])
    orange_bgr = (0x14, 0x59, 0xF2)
    assert tuple(int(v) for v in drawn[140, 100]) == orange_bgr  # left edge
    assert tuple(int(v) for v in drawn[100, 150]) == orange_bgr  # top edge
    assert tuple(int(v) for v in drawn[140, 150]) == (0, 0, 0)  # inside
    assert drawn[70:100, 100:170].any()  # the label sits above the box
    assert not canvas.any()  # the source is untouched


def test_label_moves_inside_when_there_is_no_room_above() -> None:
    """A box at the top edge gets its label inside the box instead of off screen."""
    canvas = np.zeros((200, 300, 3), dtype=np.uint8)
    drawn = visualize.draw_detections(canvas, [det("Person", 0, 20, 0, 200, 150)])
    assert drawn[2:20, 22:100].any()


def test_legend_lists_class_colours() -> None:
    """LEGEND.md has one row per class."""
    text = visualize.legend_markdown(["Person", "Car"])
    assert "| Person | #F25914 |" in text and "| Car | #2A5DB0 |" in text


def test_readme_snapshot() -> None:
    """The dataset README is stable for fixed inputs (regenerate the snapshot on purpose)."""
    meta = DatasetMeta(
        job_id="job_demo",
        app_version="0.2.0",
        created="2026-12-07",
        definition={
            "stages": [
                {"name": "validate", "config": {"dedupe": "sha256"}},
                {
                    "name": "detect",
                    "config": {"model_ref": "roboflow:default", "conf": 0.4, "roboflow": {"api_key": "env"}},
                },
                {"name": "split", "config": {"train": 0.8, "val": 0.1, "test": 0.1, "seed": 42}},
                {"name": "export", "config": {"formats": ["yolo", "coco"]}},
            ]
        },
        detector={"name": "find-bus", "source": "roboflow"},
        counts={
            "split": {"train": 8, "valid": 1, "test": 1, "not_annotated": 2},
            "cards": {"duplicated": 1, "failed": 0, "skipped": 2},
        },
    )
    text = render_readme(meta, ["bus", "car"], ["yolo", "coco"], visualized=True)
    snapshot = SNAPSHOTS / "dataset_readme.md"
    if not snapshot.exists():
        snapshot.write_text(text, encoding="utf-8")
        pytest.skip("snapshot written; run again")
    assert text == snapshot.read_text(encoding="utf-8")
    assert "api_key" not in text
