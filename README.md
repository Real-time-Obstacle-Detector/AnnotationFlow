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

</div>

---

## What it does

AnnotationFlow takes a pile of images, prepares them, annotates them with the detector you choose, and writes a
dataset you can train on.

![The pipeline: import, clean, privacy, enhance, compress, augment, detect, split and export](assets/diagrams/overview.svg)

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
| <img src="assets/diagrams/icons/import.svg" height="18" alt=""> [**Import**](#import) | Image upload, local folder, ZIP or TAR archive, public Google Drive link, video to frames |
| <img src="assets/diagrams/icons/clean.svg" height="18" alt=""> [**Clean**](#clean) | Image validation, JPEG normalisation, exact-duplicate removal |
| <img src="assets/diagrams/icons/privacy.svg" height="18" alt=""> [**Privacy**](#privacy) | Blur faces and licence plates (OpenCV YuNet). It reduces, but does not guarantee, anonymity: review before publishing |
| <img src="assets/diagrams/icons/enhance.svg" height="18" alt=""> [**Enhance**](#enhance) | CLAHE, gamma, white balance, denoise, sharpen |
| <img src="assets/diagrams/icons/compress.svg" height="18" alt=""> [**Compress**](#compress) | Resize or letterbox; JPEG, WebP, AVIF or PNG; colour quantisation |
| <img src="assets/diagrams/icons/augment.svg" height="18" alt=""> [**Augment**](#augment) | Flip, rotate, noise, brightness, contrast, gamma, HSV shift, blur; one full copy set per operation |
| <img src="assets/diagrams/icons/detect.svg" height="18" alt=""> [**Detect**](#detect) | Three model sources, confidence and NMS thresholds, class selection, optional SAM box refinement |
| <img src="assets/diagrams/icons/split-export.svg" height="18" alt=""> [**Split**](#split-export) | Train, validation and test; every copy of a source image stays in the same split |
| <img src="assets/diagrams/icons/split-export.svg" height="18" alt=""> [**Export**](#split-export) | YOLO, COCO and Pascal VOC, drawn-box images, statistics, logs and ZIP downloads |

Also below: [model download](#download) · [runtimes](#runtime) · [your own model](#custom-model) ·
[ONNX export](#onnx-export) · [where your data goes](#data-flow) · [keys and tokens](#secrets)

<a name="import"></a>

### <img src="assets/diagrams/icons/import.svg" height="26" alt=""> Import

![Five import sources pass safety checks and become an import set](assets/diagrams/import.svg)

- **Upload** images straight from the browser.
- **Local folder:** copy the files, move them, or use them where they are. System folders are refused.
- **Archive:** ZIP or TAR. Path escapes, links and device files are rejected, and size, file-count and compression-ratio
  limits stop archive bombs.
- **Google Drive:** files or folders shared with "Anyone with the link". No Google sign-in.
- **Video:** one frame every N frames or a number per second, near-identical frames removed.

<a name="clean"></a>

### <img src="assets/diagrams/icons/clean.svg" height="26" alt=""> Clean

![Each file is fingerprinted, checked for duplicates and normalised to JPEG](assets/diagrams/clean.svg)

Exact duplicates are detected by their bytes, not by how they look. Every other image is turned upright and saved
as an RGB JPEG, so the later steps all receive the same kind of file.

<a name="privacy"></a>

### <img src="assets/diagrams/icons/privacy.svg" height="26" alt=""> Privacy

![Faces and licence plates are found by two small models and blurred](assets/diagrams/privacy.svg)

Runs first, before anything else touches the pixels, so later copies are already blurred.

- Targets: faces, licence plates, or both.
- You control the blur strength, the margin around each box and the number of passes.
- Both models run on your computer through OpenCV.

> **Review before you publish.** A missed face or plate is possible.

<a name="enhance"></a>

### <img src="assets/diagrams/icons/enhance.svg" height="26" alt=""> Enhance

![Optional dark-image check, then colour, noise and detail operations](assets/diagrams/enhance.svg)

Helps objects stand out in poor light: white balance, gamma, CLAHE contrast, denoising, bilateral filtering,
sharpening and detail enhancement. Preview the result before running it on everything. Denoising is slow, and the
plan warns you.

<a name="compress"></a>

### <img src="assets/diagrams/icons/compress.svg" height="26" alt=""> Compress

![Resize or letterbox, optional colour reduction, encode, compare and keep the best file](assets/diagrams/compress.svg)

Makes a dataset smaller and faster to train on.

| Choice | Options |
|---|---|
| Size | longest side, letterbox, or unchanged |
| Colours | optional reduction by k-means palette or bit depth |
| Format | JPEG, WebP, AVIF, PNG |

The plan warns about settings that can hurt training, such as very small sizes or formats some trainers cannot read.

<a name="augment"></a>

### <img src="assets/diagrams/icons/augment.svg" height="26" alt=""> Augment

![One source image produces a separate copy set for every operation](assets/diagrams/augment.svg)

Two operations on 100 images give 300 images: the originals plus 100 copies for each operation. Detection time grows
in the same proportion, and the plan shows the numbers before you start.

<a name="detect"></a>

### <img src="assets/diagrams/icons/detect.svg" height="26" alt=""> Detect

![Choose a model source, predict, filter, optionally refine and label](assets/diagrams/detect.svg)

- **Three sources:** a Roboflow workflow, a catalog model, or your own model.
- **Text-prompt models** (Grounding DINO, OWLv2, Florence-2, YOLO-World, YOLOE) find the objects you type.
- **SAM 2.1 refinement** tightens boxes from any detector.
- One image that fails is marked and logged. The run goes on.

<a name="split-export"></a>

### <img src="assets/diagrams/icons/split-export.svg" height="26" alt=""> Split and export

![Related images are grouped, split and written with labels, statistics, logs and a ZIP](assets/diagrams/split-export.svg)

Augmented copies and frames of one video always land in the same split, so validation scores are not inflated by
near-copies of training images. A finished job can be exported again in other formats without detecting again.

<a name="jobs"></a>

### <img src="assets/diagrams/icons/jobs.svg" height="26" alt=""> Jobs and live progress

![Plan, start, run, follow and finish](assets/diagrams/jobs.svg)

The browser is only a window onto the job: close it and the work continues while the app is running. You can cancel a
run, and retry one that failed.

<a name="workspace"></a>

### <img src="assets/diagrams/icons/workspace.svg" height="26" alt=""> Workspace tools

| Tool | What it does |
|---|---|
| **Plan** | Shows image counts, estimated time and disk use, and warnings before you start |
| **Previews** | Tries a pre-processing step or a model on one image |
| **Logs** | Searchable by tag and stage, downloadable as text or ZIP |
| **Statistics** | Images, boxes and classes per split |
| **Presets** | Saves a run setup to reuse, import or export. Keys are never included |
| **Themes** | Light and dark |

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

<a name="download"></a>

### <img src="assets/diagrams/icons/download.svg" height="26" alt=""> Model download

![Pick, accept the licence, provide a token if needed, check, stream, verify and mark ready](assets/diagrams/download.svg)

- Every catalog file is pinned to an exact version, size and sha256.
- If a file changed at its source, the download stops instead of accepting it.
- Pause, resume or cancel at any time. A resumed download continues from where it stopped when the server allows it.
- Licences are shown first. Some are AGPL-3.0: read [the licence note](#models).

<a name="runtime"></a>

### <img src="assets/diagrams/icons/runtime.svg" height="26" alt=""> Runtimes

![A runtime is installed once, then loads one model per run](assets/diagrams/runtime.svg)

A *runtime* is the set of libraries one model family needs. Each gets its own environment, so installing TensorFlow
cannot break PyTorch. Sizes and storage locations are in [Installing and running](PACKAGING.md).

<a name="custom-model"></a>

### <img src="assets/diagrams/icons/custom-model.svg" height="26" alt=""> Your own model

![Add files, inspect, confirm, trust, copy or link, test and use](assets/diagrams/custom-model.svg)

| Format | Files |
|---|---|
| Ultralytics, TorchScript, RF-DETR | `.pt`, `.torchscript`, `.pth` |
| PyTorch with your own code | weights plus `adapter.py` |
| ONNX | `.onnx` |
| TensorFlow | SavedModel folder, `.keras`, `.h5`, `.tflite` |
| Hugging Face detector | model folder |

The app reads what it can from the file, you confirm the rest, and you test it on an image before using it.
Adding a model never runs anything from its files. See [How to export your model](EXPORT-YOUR-MODEL.md).

<a name="onnx-export"></a>

### <img src="assets/diagrams/icons/onnx-export.svg" height="26" alt=""> ONNX export

![A supported model is exported inside its runtime and added to your models](assets/diagrams/onnx-export.svg)

Turns a closed-class Ultralytics checkpoint, RT-DETR or D-FINE model into an ONNX file you can use elsewhere. The
exported model keeps the licence of the original.

## Quick start

**You need** Python 3.12, Node.js (for Vite 7) and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Real-time-Obstacle-Detector/AnnotationFlow.git
cd AnnotationFlow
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

![Browser, API, queue and worker, with one process per model family](assets/diagrams/architecture.svg)

The core never imports a deep-learning framework. Each model runs in a separate process inside the environment
built for its family, so their dependencies cannot collide.

| Layer | Built with |
|---|---|
| Interface | React 19, TypeScript, Vite, Radix UI, TanStack Query, Recharts, Lucide |
| API and jobs | FastAPI, SQLModel, Alembic, SQLite, server-sent events |
| Image processing | OpenCV, Pillow, NumPy |
| Model runtimes | ONNX Runtime, PyTorch, Ultralytics, Transformers, TensorFlow, LiteRT |

## Your data and keys

<a name="data-flow"></a>

### <img src="assets/diagrams/icons/data-flow.svg" height="26" alt=""> Where your data goes

![Local by default, with the network used only for the actions listed](assets/diagrams/data-flow.svg)

With a catalog model or your own model, your images are processed on your computer. Choose **Roboflow** and they are
uploaded to Roboflow; the plan says so before you start.

Code you add yourself (an `adapter.py` or a model file that can run code) is not sandboxed: it can do anything your
user account can. Only add files you trust.

<a name="secrets"></a>

### <img src="assets/diagrams/icons/secrets.svg" height="26" alt=""> Keys and tokens

![A key is held in memory, taken once by the worker and forgotten](assets/diagrams/secrets.svg)

This covers keys and tokens typed into the app. A Roboflow key that you write into your own `.env` file stays in that
file.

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

<sub>Diagrams are generated by [`assets/diagrams/build.py`](assets/diagrams/build.py): edit it and run
`python3 assets/diagrams/build.py`. Icons by [Lucide](https://lucide.dev) (ISC licence).</sub>
