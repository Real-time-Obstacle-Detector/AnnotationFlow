"""E2: score a corrected CVAT export against the hand labels and count what the annotator changed.

Takes the COCO 1.0 export of the corrected task (zip or json) and the measured correction time.

Run: uv run --no-project --with pycocotools --with pillow --with pyyaml --with numpy python e2_score_corrections.py \
    --export corrected.zip --seconds <total correction seconds>
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

from common import DATA, HERE, RESULTS, WORK, flat, load_json_gz
from scoring import iou

UNCHANGED_IOU = 0.99  # allows for the rounding of a YOLO import and a CVAT export


def read_export(path: Path) -> dict:
    """The COCO document inside a CVAT export zip, or a plain COCO json file."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            name = next(n for n in archive.namelist() if n.endswith(".json"))
            return json.loads(archive.read(name))
    return json.loads(path.read_text())


def boxes_by_stem(doc: dict) -> dict[str, list[list[float]]]:
    """COCO boxes grouped by image file stem."""
    stems = {image["id"]: Path(image["file_name"]).stem for image in doc["images"]}
    grouped: dict[str, list[list[float]]] = {stem: [] for stem in stems.values()}
    for ann in doc["annotations"]:
        grouped[stems[ann["image_id"]]].append(ann["bbox"])
    return grouped


def count_changes(before: dict, after: dict) -> dict[str, int]:
    """Pre-labels accepted unchanged, adjusted or deleted, and boxes added."""
    counts = {"unchanged": 0, "adjusted": 0, "deleted": 0, "added": 0}
    for stem, old in before.items():
        left = list(after.get(stem, []))
        for box in old:
            best = max(left, key=lambda other: iou(box, other), default=None)
            overlap = iou(box, best) if best else 0.0
            if overlap < 0.5:
                counts["deleted"] += 1
                continue
            counts["unchanged" if overlap >= UNCHANGED_IOU else "adjusted"] += 1
            left.remove(best)
        counts["added"] += len(left)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--seconds", type=float, required=True, help="total correction time")
    parser.add_argument("--run", default="grounding-dino_conf0.25", help="pre-labels that were corrected")
    parser.add_argument("--out", type=Path, default=RESULTS / "e2")
    args = parser.parse_args()

    truth = flat("all", ("train", "valid", "test"))
    corrected = read_export(args.export)
    before = boxes_by_stem(load_json_gz(RESULTS / "e1" / args.run / "predictions_coco.json.gz"))
    after = boxes_by_stem(corrected)
    missing = sorted(set(before) - set(after))
    if missing:
        raise SystemExit(f"{len(missing)} images are missing from the export, for example {missing[0]}")

    WORK.mkdir(parents=True, exist_ok=True)
    pred = WORK / "corrected.json"
    pred.write_text(json.dumps(corrected))
    args.out.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, str(HERE / "scoring.py"), "--gt-images", str(truth / "images"), "--gt-labels",
         str(truth / "labels"), "--gt-yaml", str(DATA / "data.yaml"), "--pred-coco", str(pred),
         "--out", str(args.out / "metrics.json")],
        check=True, stdout=subprocess.DEVNULL,
    )
    summary = {
        "pre_labels": args.run,
        "images": len(before),
        "seconds_total": args.seconds,
        "seconds_per_image": round(args.seconds / len(before), 2),
        "changes": count_changes(before, after),
    }
    (args.out / "effort.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
