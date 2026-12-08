<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="frontend/src/assets/logos/walksentry-mark-on-dark.svg">
  <img src="frontend/src/assets/logos/walksentry-mark.svg" alt="Walksentry" height="84">
</picture>

# AnnotationFlow

**Turn raw images into clean, ready-to-train object-detection datasets, on your own computer.**

Developed by **[Abtin Zandi](https://github.com/Abtinz)**

![Version 0.2.0](https://img.shields.io/badge/version-0.2.0-f25914?style=flat-square)
![Status: pre-release](https://img.shields.io/badge/status-pre--release-8a8178?style=flat-square)
![License: MIT](https://img.shields.io/badge/license-MIT-2f7d4f?style=flat-square)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab?style=flat-square&logo=python&logoColor=white)
![Runs locally](https://img.shields.io/badge/runs-locally-1f1b17?style=flat-square)

![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-20232a?style=flat-square&logo=react&logoColor=61dafb)
![TypeScript](https://img.shields.io/badge/TypeScript-3178c6?style=flat-square&logo=typescript&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-646cff?style=flat-square&logo=vite&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003b57?style=flat-square&logo=sqlite&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5c3ee8?style=flat-square&logo=opencv&logoColor=white)

![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-042aff?style=flat-square&logo=ultralytics&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-005ced?style=flat-square&logo=onnx&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-ff6f00?style=flat-square&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-d00000?style=flat-square&logo=keras&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-ffd21e?style=flat-square&logo=huggingface&logoColor=black)
![Roboflow](https://img.shields.io/badge/Roboflow-6706ce?style=flat-square&logo=roboflow&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-20beff?style=flat-square&logo=kaggle&logoColor=white)

[Screenshots](#screenshots) · [Features](#features) · [Models](#models) · [Quick start](#quick-start) · [Principles](#principles) · [Versioning](#versioning)

<br>

<img src="assets/readme/detections.jpg" alt="A portrait with boxes around the person, the tie and a hat badge, each with a class name and score" width="420">

<sub>Real output of YOLOX-s on a public-domain portrait (Grace Hopper, U.S. Navy).</sub>

</div>

---

## What it does

AnnotationFlow takes a pile of images, prepares them, annotates them with the detector you choose, and writes a
dataset you can train on.

```mermaid
flowchart LR
    A[Import] --> B[Validate and<br>deduplicate] --> C[Privacy] --> D[Enhance] --> E[Compress] --> F[Augment] --> G[Detect] --> H[Split] --> I[Export]
```

Every step between validation and detection is optional. A run is a queued job with live progress, searchable
logs and statistics, and you can save its setup as a preset.

## Screenshots

<table>
  <tr>
    <td width="50%"><img src="assets/readme/run-pipeline.png" alt="The Run tab with the plan, the stage stepper and the live log"></td>
    <td width="50%"><img src="assets/readme/results-dark.png" alt="Dataset statistics in the dark theme: images per split and status counts"></td>
  </tr>
  <tr>
    <td align="center"><sub>Plan, run and follow every stage</sub></td>
    <td align="center"><sub>Statistics, in light or dark</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="assets/readme/model-catalog.png" alt="The model catalog with Walksentry ROD models, licences and download sizes"></td>
    <td width="50%"><img src="assets/readme/add-your-model.png" alt="The Add your model dialog with a tile for each framework"></td>
  </tr>
  <tr>
    <td align="center"><sub>Ready-made models with licence and size</sub></td>
    <td align="center"><sub>Bring your own model</sub></td>
  </tr>
</table>

## Features

| Area | What you get |
|---|---|
| **Import** | Image upload, local folder, ZIP or TAR archive, public Google Drive link, video to frames |
| **Clean** | Image validation, JPEG normalisation, exact-duplicate removal |
| **Privacy** | Blur faces and licence plates (OpenCV YuNet). It reduces, but does not guarantee, anonymity: review before publishing |
| **Enhance** | CLAHE, gamma, white balance, denoise, sharpen |
| **Compress** | Resize or letterbox; JPEG, WebP, AVIF or PNG; colour quantisation |
| **Augment** | Flip, rotate, noise, brightness, contrast, gamma, HSV shift, blur; one full copy set per operation |
| **Detect** | Three model sources, confidence and NMS thresholds, class selection, optional SAM box refinement |
| **Split** | Train, validation and test; every copy of a source image stays in the same split |
| **Export** | YOLO, COCO and Pascal VOC, drawn-box images, statistics, logs and ZIP downloads |

## Models

Pick one of three sources in the sidebar.

| Source | Where it runs | Your images |
|---|---|---|
| **Roboflow** workflow | Roboflow's servers | are uploaded to Roboflow |
| **Walksentry and open models** | your computer | stay with you |
| **Your own model** | your computer | stay with you |

### Walksentry ROD: obstacle detection for blind and low-vision navigation

Detectors trained on [ROD-Dataset](https://huggingface.co/datasets/Abtinzandi/Obstacle-Detection-Dataset-YOLO),
a pedestrian-perspective set of urban obstacle classes
([paper](https://arxiv.org/abs/2611.00681), [Kaggle](https://www.kaggle.com/datasets/abtinzandi/obstacle-detection-dataset)).

| Models | Classes | Format |
|---|---|---|
| YOLO26n, YOLO11n, YOLOv8n, YOLOv8s | 25 | Ultralytics |
| YOLOv8 (float32 and int8), YOLOv12 | 18 | TFLite, as used in the [Walksentry Android app](https://github.com/Real-time-Obstacle-Detector/Android-Application) |

### Open models

54 catalog entries in total, each pinned to an exact file version and sha256.

| Family | Variants | Task | Licence |
|---|---|---|---|
| Ultralytics **YOLO26**, **YOLO11** | n, s, m, l, x | COCO 80 classes | AGPL-3.0 |
| **YOLOX** | nano, tiny, s, m, l, x | COCO 80 classes | Apache-2.0 |
| **RF-DETR** | nano, small, medium, base, large | COCO 80 classes | Apache-2.0 |
| **D-FINE** | n, s, m, l, x | COCO 80 classes | Apache-2.0 |
| **RT-DETRv2** | R18, R34, R50, R101 | COCO 80 classes | Apache-2.0 |
| **DETR** | ResNet-50 | COCO classes | Apache-2.0 |
| **Grounding DINO** | tiny, base | any object you type | Apache-2.0 |
| **OWLv2** | base, large | any object you type | Apache-2.0 |
| **Florence-2** | base, large | any object you type | MIT |
| **YOLO-World v2** | s, m, l | any object you type | AGPL-3.0 |
| **YOLOE-26** | s, m, l | any object you type | AGPL-3.0 |
| **SAM 2.1** | tiny, small, base+, large | tightens any detector's boxes | Apache-2.0 |

> **Check the licence before you ship.** The Ultralytics models and the ROD weights trained with them are
> AGPL-3.0: distributing a product or offering a service built on them means meeting the AGPL-3.0 terms or holding
> an Ultralytics Enterprise licence. The app shows each licence before download. This is a summary, not legal advice.

### Your own model

| Format | Files |
|---|---|
| Ultralytics, TorchScript, RF-DETR | `.pt`, `.torchscript`, `.pth` |
| PyTorch with your own code | weights plus `adapter.py` |
| ONNX | `.onnx` |
| TensorFlow | SavedModel folder, `.keras`, `.h5`, `.tflite` |
| Hugging Face detector | model folder |

The app reads what it can from the file, you confirm the rest, and you test it on an image before using it.
See [How to export your model](EXPORT-YOUR-MODEL.md).

## Quick start

**You need** Python 3.12, Node.js (for Vite 7) and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Real-time-Obstacle-Detector/AnnotationFlow.git
cd AnnotationFlow
git checkout feat/v0.2   # until 0.2.0 is merged into main
./setup.sh
./run.sh
```

Open **http://127.0.0.1:8081**.

1. **Import** some images.
2. **Choose a model** in the sidebar. The app asks before it downloads a model or installs a runtime.
3. Press **Start** on the Run tab, then download the dataset from **Results**.

For the Roboflow source, put your key, workspace and workflow in `.env` (created by `./setup.sh`):

```env
ROBOFLOW_API_KEY=replace_with_your_roboflow_api_key
ROBOFLOW_WORKSPACE_NAME=your_workspace
ROBOFLOW_WORKFLOW_ID=your_workflow
```

**Port 8000 already in use?** Set `API_PORT=8001` in `.env` and start with
`VITE_API_PROXY=http://127.0.0.1:8001 ./run.sh`.

Windows, runtime sizes, storage locations and uninstalling: [Installing and running](PACKAGING.md).

## Dataset output

```text
dataset/
├── train/  images/  labels/
├── valid/  images/  labels/
├── test/   images/  labels/
└── data.yaml
```

YOLO labels are `class_id x_center y_center width height`, normalised to `0..1`. COCO JSON and Pascal VOC XML can be
written alongside.

## Architecture

```mermaid
flowchart LR
    UI[React interface] <-->|REST and live events| API[FastAPI]
    API <--> DB[(SQLite queue)]
    DB <--> W[Worker]
    W <-->|JSON lines| H1[rt-onnx]
    W <-->|JSON lines| H2[rt-torch]
    W <-->|JSON lines| H3[rt-transformers]
    W <-->|JSON lines| H4[rt-tf]
```

The core never imports a deep-learning framework. Each model runs in a separate process inside the environment
built for its family, so their dependencies cannot collide.

| Layer | Built with |
|---|---|
| Interface | React 19, TypeScript, Vite, Radix UI, TanStack Query, Recharts, Lucide |
| API and jobs | FastAPI, SQLModel, Alembic, SQLite, server-sent events |
| Image processing | OpenCV, Pillow, NumPy |
| Model runtimes | ONNX Runtime, PyTorch, Ultralytics, Transformers, TensorFlow, LiteRT |

## Principles

1. **Local first.** The app listens on `127.0.0.1` only. Images leave your computer only if you choose Roboflow.
2. **Ask before fetching.** No model download or runtime install happens without your confirmation.
3. **Verify what arrives.** Catalog files are pinned and checked against their sha256.
4. **Never keep secrets.** Hub tokens are used for one download and are not stored or logged.
5. **Untrusted code needs consent.** Adapters and files that can run code on load require an explicit opt-in.
6. **Isolate dependencies.** One environment per model family.
7. **No leakage between splits.** A source image and its augmented copies stay together.
8. **No invented numbers.** Speed and memory appear only where they were measured.

## Versioning

AnnotationFlow follows [Semantic Versioning](https://semver.org/). While the major version is `0`, a minor release
may contain breaking changes. The HTTP API is versioned separately under `/api/v1`.

| Version | Highlights |
|---|---|
| **0.2.0** (pre-release) | Local models, your own models, model catalog, text-prompt detection, pre-processing, new interface |
| **0.1.0** | Roboflow workflow to a YOLO dataset |

Full history: [CHANGELOG](CHANGELOG.md).

## Project status

0.2.0 is a **pre-release**.

- Developed and checked on **macOS (Apple Silicon)**. Linux, Windows and NVIDIA GPUs are not tested yet.
- Not every catalog size has been run end to end.
- Training a model on an exported dataset has not yet been part of the release checks.
- SAM 3 is not included. Moving the model folder from the app is not supported yet.

## Development

```bash
cd backend && uv run ruff check . && uv run mypy && uv run lint-imports && uv run pytest
cd frontend && npm test && npm run build
```

After changing API routes, refresh the typed client:

```bash
cd backend && uv run python -c "import json; from app.main import create_app; json.dump(create_app().openapi(), open('../frontend/openapi.json', 'w'), indent=1)"
cd ../frontend && npm run gen:api
```

Contributions are welcome. Please keep API keys, private datasets, model weights and generated output out of the
repository.

## Author

**AnnotationFlow is developed by [Abtin Zandi](https://github.com/Abtinz)**, as part of the Walksentry work on
real-time obstacle detection.

## Licence

The application is released under the [MIT License](LICENSE). Models keep their own licences (see
[Models](#models)). Product names and logos belong to their owners and are used only to identify them.
