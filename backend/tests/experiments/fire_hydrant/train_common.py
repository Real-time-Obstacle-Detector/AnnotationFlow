"""Train YOLO11n on the 205 training images with one label source and evaluate on the 25 hand-labeled test images.

Validation labels (checkpoint selection, early stopping) and test labels are always hand-drawn.
Run with a Python that has Ultralytics, e.g. ~/.annotationflow/runtimes/rt-torch/venv/bin/python.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from common import DATA, RESULTS, WORK, load_json_gz, scrub

os.environ.setdefault("YOLO_CONFIG_DIR", str(WORK / "ultralytics-config"))

SETTINGS = {"epochs": 50, "patience": 20, "imgsz": 640, "batch": 16, "seed": 0, "deterministic": True,
            "device": "mps", "workers": 4}


def predicted_labels(run: str) -> dict[str, list[str]]:
    """YOLO label lines per image stem from a stored E1 prediction record."""
    doc = load_json_gz(RESULTS / "e1" / run / "predictions_coco.json.gz")
    images = {image["id"]: image for image in doc["images"]}
    lines: dict[str, list[str]] = {Path(image["file_name"]).stem: [] for image in doc["images"]}
    for ann in doc["annotations"]:
        image = images[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        lines[Path(image["file_name"]).stem].append(
            f"0 {(x + w / 2) / image['width']:.6f} {(y + h / 2) / image['height']:.6f} "
            f"{w / image['width']:.6f} {h / image['height']:.6f}"
        )
    return lines


def train(name: str, label_run: str | None) -> None:
    """Build the dataset (hand labels, or predicted labels for the training split), train, test and record."""
    from ultralytics import YOLO

    root = WORK / "e3" / name
    shutil.rmtree(root, ignore_errors=True)
    predicted = predicted_labels(label_run) if label_run else None
    boxes = 0
    for split in ("train", "valid", "test"):
        shutil.copytree(DATA / split / "images", root / split / "images")
        (root / split / "labels").mkdir(parents=True)
        for image in (root / split / "images").iterdir():
            target = root / split / "labels" / f"{image.stem}.txt"
            if split == "train" and predicted is not None:
                rows = predicted[image.stem]
                target.write_text("".join(f"{row}\n" for row in rows))
            else:
                shutil.copy(DATA / split / "labels" / target.name, target)
            if split == "train":
                boxes += len([row for row in target.read_text().splitlines() if row.strip()])
    data = root / "data.yaml"
    data.write_text(f"path: {root}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
                    "names: [fire_hydrant]\n")

    model = YOLO(str(WORK / "yolo11n.pt"))
    model.train(data=str(data), project=str(WORK / "runs"), name=name, exist_ok=True, **SETTINGS)
    run_dir = Path(model.trainer.save_dir)
    best = YOLO(str(model.trainer.best))
    test = best.val(data=str(data), split="test", project=str(WORK / "runs"), name=f"{name}-test",
                    exist_ok=True, imgsz=SETTINGS["imgsz"], device=SETTINGS["device"], plots=True)

    out = RESULTS / "e3" / name
    shutil.rmtree(out, ignore_errors=True)
    for folder, target in ((run_dir, out / "train"), (Path(test.save_dir), out / "test")):
        target.mkdir(parents=True, exist_ok=True)
        for path in folder.iterdir():
            # Charts, per-epoch table and settings only: no weights and no photo mosaics.
            is_photo = path.name.startswith(("train_batch", "val_batch"))
            if path.suffix in {".csv", ".yaml", ".png", ".jpg"} and not is_photo:
                if path.suffix in {".csv", ".yaml"}:
                    (target / path.name).write_bytes(scrub(path.read_bytes()))
                else:
                    shutil.copy(path, target / path.name)
    metrics = {
        "label_source": label_run or "hand labels",
        "train_boxes": boxes,
        "epochs_run": sum(1 for _ in (run_dir / "results.csv").open()) - 1,
        "settings": SETTINGS,
        "test_images": 25,
        "precision": float(test.box.mp),
        "recall": float(test.box.mr),
        "mAP50": float(test.box.map50),
        "mAP50_95": float(test.box.map),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(name, json.dumps(metrics), flush=True)
