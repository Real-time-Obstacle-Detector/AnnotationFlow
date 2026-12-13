"""Score AnnotationFlow labels against ROD ground truth (Experiment E1 of plans/06-EVALUATION.md).

Inputs
  --gt-images  folder with the ground-truth images (e.g. ROD test/images)
  --gt-labels  folder with the YOLO ground-truth labels (ROD test/labels)
  --gt-yaml    ROD data.yaml (class names in index order)
  --pred-coco  one or more AnnotationFlow COCO files: <job>/dataset/annotations/coco/instances_*.json
               (export the job with formats ["yolo","coco"]; COCO keeps the detector score)
  --out        JSON file for the results

Matching rules
  * Images are matched by file stem (AnnotationFlow keeps the stem when it normalises to .jpg).
  * Classes are matched by NAME, case-insensitive, after fixing the known "Teraffic Barrel" typo, because
    AnnotationFlow renumbers class ids in order of first appearance. Predicted classes with no GT twin are reported
    and ignored; for open-vocabulary runs, name the prompts exactly like the ROD classes.
  * AP is computed by pycocotools (COCO mAP@[.50:.95] and AP50) on every GT class, or on those given in
    --classes (use it for a closed-set model that covers only part of ROD).
  * Polygon label lines are scored as their enclosing boxes.
  * Precision/recall are reported at the score threshold used in the run (all exported boxes), greedy IoU >= 0.5,
    class-aware.

Usage
  pip install pycocotools pillow pyyaml numpy
  python eval_against_gt.py --gt-images ROD/test/images --gt-labels ROD/test/labels --gt-yaml ROD/data.yaml \
      --pred-coco job/dataset/annotations/coco/instances_train.json --out results/e1_rod-yolo26n.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def norm(name: str) -> str:
    """Normalise a class name for matching."""
    name = name.strip().lower().replace("_", " ").replace("teraffic", "traffic")
    return {"bicycle": "bike", "potted plant": "plant pot"}.get(name, name)  # COCO names of ROD classes


def load_gt(images: Path, labels: Path, names: list[str]) -> dict:
    """Build a COCO ground-truth document from YOLO labels."""
    doc: dict = {"images": [], "annotations": [], "categories": []}
    doc["categories"] = [{"id": i + 1, "name": n} for i, n in enumerate(names)]
    ann_id = 1
    for img_id, path in enumerate(sorted(p for p in images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES), 1):
        with Image.open(path) as im:
            w, h = im.size
        doc["images"].append({"id": img_id, "file_name": path.name, "stem": path.stem, "width": w, "height": h})
        label = labels / f"{path.stem}.txt"
        if not label.exists():
            continue
        for line in label.read_text().split("\n"):
            parts = line.split()
            if not parts:
                continue
            c, values = int(parts[0]), [float(v) for v in parts[1:]]
            if len(values) == 4:
                xc, yc, bw, bh = values
            elif len(values) >= 6 and len(values) % 2 == 0:  # polygon: take its enclosing box
                xs, ys = values[0::2], values[1::2]
                xc, yc = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                bw, bh = max(xs) - min(xs), max(ys) - min(ys)
            else:
                raise ValueError(f"{label}: unreadable label line: {line!r}")
            x, y, ww, hh = (xc - bw / 2) * w, (yc - bh / 2) * h, bw * w, bh * h
            doc["annotations"].append(
                {"id": ann_id, "image_id": img_id, "category_id": c + 1, "bbox": [x, y, ww, hh],
                 "area": ww * hh, "iscrowd": 0}
            )
            ann_id += 1
    return doc


def load_pred(files: list[Path], gt: dict) -> tuple[list[dict], set[str]]:
    """Convert AnnotationFlow COCO files to a detection list in GT image/category ids."""
    stem_to_id = {im["stem"]: im["id"] for im in gt["images"]}
    gt_cat = {norm(c["name"]): c["id"] for c in gt["categories"]}
    dets, unmatched = [], set()
    for file in files:
        doc = json.loads(file.read_text())
        cat_name = {c["id"]: c["name"] for c in doc["categories"]}
        img_stem = {im["id"]: Path(im["file_name"]).stem for im in doc["images"]}
        for a in doc["annotations"]:
            name = norm(cat_name[a["category_id"]])
            if name not in gt_cat:
                unmatched.add(cat_name[a["category_id"]])
                continue
            stem = img_stem[a["image_id"]]
            if stem not in stem_to_id:
                continue
            dets.append({"image_id": stem_to_id[stem], "category_id": gt_cat[name], "bbox": a["bbox"],
                         "score": float(a.get("score", 1.0))})
    return dets, unmatched


def iou(a: list[float], b: list[float]) -> float:
    """IoU of two COCO xywh boxes."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0.0, min(ax2, bx2) - max(a[0], b[0])), max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def precision_recall(gt: dict, dets: list[dict], cats: set[int]) -> tuple[float, float, int, int, int]:
    """Greedy class-aware matching at IoU >= 0.5 over all exported boxes."""
    gts = defaultdict(list)
    for a in gt["annotations"]:
        if a["category_id"] in cats:
            gts[(a["image_id"], a["category_id"])].append(a["bbox"])
    preds = defaultdict(list)
    for d in sorted(dets, key=lambda d: -d["score"]):
        preds[(d["image_id"], d["category_id"])].append(d["bbox"])
    tp = fp = 0
    for key, boxes in preds.items():
        used = [False] * len(gts.get(key, []))
        for b in boxes:
            best, best_j = 0.0, -1
            for j, g in enumerate(gts.get(key, [])):
                if not used[j]:
                    v = iou(b, g)
                    if v > best:
                        best, best_j = v, j
            if best >= 0.5:
                used[best_j] = True
                tp += 1
            else:
                fp += 1
    n_gt = sum(len(v) for v in gts.values())
    fn = n_gt - tp
    return (tp / (tp + fp) if tp + fp else 0.0), (tp / n_gt if n_gt else 0.0), tp, fp, fn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt-images", type=Path, required=True)
    parser.add_argument("--gt-labels", type=Path, required=True)
    parser.add_argument("--gt-yaml", type=Path, required=True)
    parser.add_argument("--pred-coco", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--classes", help="comma-separated GT classes the model can output (default: all)")
    args = parser.parse_args()

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    names = yaml.safe_load(args.gt_yaml.read_text())["names"]
    names = list(names.values()) if isinstance(names, dict) else list(names)
    gt = load_gt(args.gt_images, args.gt_labels, names)
    dets, unmatched = load_pred(args.pred_coco, gt)
    # Score every class the model could output, including those it never predicted.
    wanted = {norm(n) for n in args.classes.split(",")} if args.classes else {norm(n) for n in names}
    unknown = wanted - {norm(n) for n in names}
    if unknown:
        parser.error(f"--classes not in data.yaml: {sorted(unknown)}")
    cats = [i for i, n in enumerate(names, 1) if norm(n) in wanted]
    dets = [d for d in dets if d["category_id"] in set(cats)]

    coco_gt = COCO()
    coco_gt.dataset = {k: v for k, v in gt.items()}
    coco_gt.createIndex()
    result: dict = {"images": len(gt["images"]), "gt_boxes": len(gt["annotations"]), "pred_boxes": len(dets),
                    "unmatched_pred_classes": sorted(unmatched), "evaluated_classes": [names[c - 1] for c in cats]}
    if dets:
        coco_dt = coco_gt.loadRes(dets)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.catIds = cats
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        result["mAP50_95"], result["mAP50"] = float(ev.stats[0]), float(ev.stats[1])
        per_class = {}
        prec = ev.eval["precision"]  # [T, R, K, A, M]
        for k, cat in enumerate(cats):
            p50 = prec[0, :, k, 0, -1]
            p_all = prec[:, :, k, 0, -1]
            per_class[names[cat - 1]] = {
                "AP50": float(np.mean(p50[p50 > -1])) if (p50 > -1).any() else None,
                "AP50_95": float(np.mean(p_all[p_all > -1])) if (p_all > -1).any() else None,
            }
        result["per_class"] = per_class
    p, r, tp, fp, fn = precision_recall(gt, dets, set(cats))
    result.update({"precision": p, "recall": r, "tp": tp, "fp": fp, "fn": fn})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "per_class"}, indent=2))


if __name__ == "__main__":
    main()
