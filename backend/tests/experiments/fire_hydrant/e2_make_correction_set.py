"""E2: convert stored E1 predictions into files for correcting them in CVAT.

Writes images.zip, the same pre-labels in two CVAT import formats (YOLO 1.1 and Ultralytics YOLO Detection 1.0)
and the label definition for CVAT's Raw tab. Needs only the standard library.

Run: python e2_make_correction_set.py [--run grounding-dino_conf0.25] [--out ~/Desktop/E2-correct]
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from common import DATA, RESULTS, SPLITS, load_json_gz

LABEL = "fire_hydrant"


def yolo_rows(run: str) -> dict[str, str]:
    """YOLO label text per image file stem from a stored prediction record."""
    doc = load_json_gz(RESULTS / "e1" / run / "predictions_coco.json.gz")
    images = {image["id"]: image for image in doc["images"]}
    rows = {Path(image["file_name"]).stem: "" for image in doc["images"]}
    for ann in doc["annotations"]:
        image = images[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        rows[Path(image["file_name"]).stem] += (
            f"0 {(x + w / 2) / image['width']:.6f} {(y + h / 2) / image['height']:.6f} "
            f"{w / image['width']:.6f} {h / image['height']:.6f}\n"
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="grounding-dino_conf0.25", help="folder name under results/e1")
    parser.add_argument("--out", type=Path, default=Path.home() / "Desktop/E2-correct")
    args = parser.parse_args()

    images = sorted(p for split in SPLITS for p in (DATA / split / "images").iterdir() if not p.name.startswith("."))
    rows = yolo_rows(args.run)
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out / "images.zip", "w") as archive:
        for path in images:
            archive.write(path, path.name)
    with zipfile.ZipFile(out / "prelabels_yolo1.1.zip", "w") as archive:
        archive.writestr("obj.names", f"{LABEL}\n")
        archive.writestr("obj.data", "classes = 1\nnames = obj.names\ntrain = train.txt\n")
        archive.writestr("train.txt", "".join(f"obj_train_data/{p.name}\n" for p in images))
        for path in images:
            archive.writestr(f"obj_train_data/{path.stem}.txt", rows[path.stem])
    with zipfile.ZipFile(out / "prelabels_ultralytics.zip", "w") as archive:
        archive.writestr("data.yaml", f"path: ./\ntrain: train.txt\nnames:\n  0: {LABEL}\n")
        archive.writestr("train.txt", "".join(f"images/train/{p.name}\n" for p in images))
        for path in images:
            archive.writestr(f"labels/train/{path.stem}.txt", rows[path.stem])
    (out / "cvat_labels_raw.json").write_text(json.dumps([{"name": LABEL, "attributes": []}]))
    print(f"{len(images)} images, {sum(t.count(chr(10)) for t in rows.values())} boxes -> {out}")


if __name__ == "__main__":
    main()
