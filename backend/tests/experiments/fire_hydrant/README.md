# Fire hydrant experiments

Scripts and records for the single-class case study in the AnnotationFlow paper. pytest does not collect them.

## Data

Roboflow `abtinzandi/fire-hydrant-pglp2`, version 2, YOLOv8 format (CC BY 4.0): 255 images, 255 boxes,
205 train / 25 valid / 25 test. Set `FIRE_HYDRANT_DIR` to the folder (default `~/Desktop/FireHydrant`).
The photographs also appear in the ROD dataset in the same splits, so the ROD-trained model has seen the
205 training images.

## Scripts

| Script | What it does | Needs |
|---|---|---|
| `e1_rod_yolo26n.py` | Label agreement, ROD YOLO26n | running app (`./run.sh`) |
| `e1_coco_yolo26n.py` | Label agreement, COCO YOLO26n | running app |
| `e1_grounding_dino.py` | Label agreement, Grounding DINO | running app |
| `e1_grounding_dino_sam.py` | Label agreement, Grounding DINO + SAM 2.1 | running app |
| `e2_make_correction_set.py` | Converts E1 predictions into CVAT import files | the E1 record |
| `e2_score_corrections.py` | Scores a corrected CVAT export and counts the changes | export and time |
| `scoring.py` | Compares any COCO predictions with YOLO ground truth | pycocotools |
| `e3_train_hand_labels.py` | YOLO11n on hand labels | Ultralytics |
| `e3_train_grounding_dino.py` | YOLO11n on Grounding DINO labels | the E1 record |
| `e3_train_grounding_dino_sam.py` | YOLO11n on Grounding DINO + SAM 2.1 labels | the E1 record |

Each script's docstring gives its run command. Download each model and install its runtime in the app first.

## CVAT correction recording

The last of five review sessions on the Grounding DINO pre-labels, about 18 times faster than real time.

![Checking and correcting pre-labels in CVAT](media/cvat_correction.gif)

`results/e2/effort.json` holds the session times. The corrected labels were not exported, so they are not scored.

## Results

`results/e1/<run>/` holds the job definition, logs, predictions and metrics. `results/e3/<model>/` holds the
per-epoch table (`train/results.csv`), charts, settings and test metrics. Photographs and trained weights are
not stored; they stay under `~/.cache/fire-hydrant-experiments`.
