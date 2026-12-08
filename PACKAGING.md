# Installing and running AnnotationFlow

[Home](README.md) · [Installing](PACKAGING.md) · [Your own model](EXPORT-YOUR-MODEL.md) · [Changelog](CHANGELOG.md)

AnnotationFlow runs on your own computer. The API and the web interface listen on `127.0.0.1` only.

## What you need

| | |
|---|---|
| Python | 3.12 |
| Node.js | a version that runs Vite 7 |
| uv | <https://docs.astral.sh/uv/>. Needed to install model runtimes; without it only Roboflow works |
| Disk | a few hundred MB for the app, plus the runtimes and models you choose |

## macOS and Linux

```bash
./setup.sh   # creates backend/.venv and installs the web interface
./run.sh     # API, worker and web interface; open http://127.0.0.1:8081
```

## Windows

The scripts are POSIX shell scripts. Use WSL, or start the three parts yourself in three terminals:

```powershell
cd backend; uv sync --no-dev
$env:INTERNAL_SECRET = [guid]::NewGuid().ToString("N"); $env:INTERNAL_API_URL = "http://127.0.0.1:8000"
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
.venv\Scripts\python -m app.worker      # in a second terminal with the same two variables
cd frontend; npm install; npm run dev -- --host 127.0.0.1 --port 8081
```

Native Windows has not been tested yet.

## Model runtimes

Each model family has its own environment, installed only after you confirm it in the app. Sizes measured on an
Apple Silicon Mac; NVIDIA builds are larger.

| Runtime | Runs | About |
|---|---|---|
| `rt-onnx` | ONNX, YOLOX | 200 MB |
| `rt-torch` | Ultralytics, YOLO-World, YOLOE, TorchScript, RF-DETR, adapters | 1.1 GB |
| `rt-transformers` | D-FINE, RT-DETR, DETR, Grounding DINO, OWLv2, Florence-2, SAM 2.1 | 900 MB |
| `rt-tf` | TensorFlow SavedModel, Keras, TFLite | 1.5 GB |

After an app update, remove and reinstall a runtime if a model reports a missing package.

## Where things are stored

Everything is under one folder: `~/.annotationflow` (macOS and Linux) or `%LOCALAPPDATA%\AnnotationFlow`
(Windows). Set `ANNOTATIONFLOW_HOME` to move it.

| Folder | Content |
|---|---|
| `models/` | downloaded models and your copied models (`MODELS_DIR` changes this) |
| `runtimes/` | the model runtimes |
| `jobs/` | datasets, logs and statistics of each run |

To uninstall, delete the app folder and the folder above. Package downloads may also remain in uv's cache
(`uv cache clean`).

## Network use

The app goes online only when you ask it to:

- **Roboflow source:** your images are uploaded to Roboflow.
- **Downloading a model:** from Hugging Face, Kaggle, GitHub, OpenAI (CLIP weights) or Roboflow.
- **Installing a runtime:** packages from PyPI, the PyTorch index and one pinned archive from GitHub.
- **Google Drive import** and the **privacy model** download.

Models run offline. Access tokens are used for one download and never stored.

---

AnnotationFlow is developed by [Abtin Zandi](https://github.com/Abtinz).
