# Dataset job_demo

Created by AnnotationFlow 0.2.0 on 2026-12-07.

## Model

- Detector: find-bus (source: roboflow)
- Model reference: `roboflow:default`
- Confidence threshold: 0.4
- Licence: set by the model provider. For a Roboflow workflow, check the licence of the model it runs.

## Pipeline

| Stage | Settings |
|---|---|
| validate | dedupe sha256 |
| detect | conf 0.4, model_ref roboflow:default |
| split | seed 42, test 0.1, train 0.8, val 0.1 |
| export | formats yolo, coco |

## Classes

2 classes: `bus`, `car`

## Split

Ratios train 0.8, valid 0.1, test 0.1; seed 42. Copies of one source image and frames of one video always stay in the same split.

| Split | Images |
|---|---|
| train | 8 |
| valid | 1 |
| test | 1 |
| not annotated | 2 |

Duplicates removed: 1. Failed: 0. Skipped: 2.

## Layout

- `train/`, `valid/`, `test/`: `images/` (shared by every format) and `labels/` (YOLO)
- `data.yaml`: Ultralytics dataset file (`path: .`).
- `annotations/coco/instances_<split>.json`: COCO. `bbox` is `[x, y, w, h]` in pixels, category ids start at 1, `file_name` is relative to the split's `images/` folder.
- `stats/`: `summary.json`, `per_class.csv`, `per_split.csv`, `per_source.csv`.
- `logs/`: `job.txt`, one TXT per stage and `job.jsonl`.
- `../visualized/`: the same images with boxes drawn; `LEGEND.md` lists the class colours.

Labels were produced by a model and are not hand-checked. Review them before you train.
