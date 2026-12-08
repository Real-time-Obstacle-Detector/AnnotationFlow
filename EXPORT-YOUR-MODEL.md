# How to export your model for AnnotationFlow

[Home](README.md) · [Installing](PACKAGING.md) · [Your own model](EXPORT-YOUR-MODEL.md) · [Changelog](CHANGELOG.md)

AnnotationFlow runs your model on your own computer. Add it on the **My models** tab: pick the framework, point
at the file, check the detected details, then try it on one image.

## What you can add

| You have | Add it as | Runtime env |
|---|---|---|
| Ultralytics `.pt` (YOLOv5u, v8, 11, 12, 26) | Ultralytics | rt-torch |
| `.torchscript` | TorchScript | rt-torch |
| RF-DETR `.pth` | RF-DETR (choose the size) | rt-torch |
| Weights only (`state_dict`) | PyTorch with custom code | rt-torch |
| `.onnx` | ONNX | rt-onnx |
| `.tflite` | LiteRT (TFLite) | rt-tf |
| SavedModel folder | TensorFlow | rt-tf |
| `.keras`, `.h5` | Keras | rt-tf |
| Hugging Face detector folder | Hugging Face | rt-transformers |

A runtime env is installed only after you confirm it in the app.

## Ultralytics models

You can add the `.pt` file as it is. To run it without PyTorch, export it first:

```python
from ultralytics import YOLO

model = YOLO("best.pt")
model.export(format="onnx")         # best.onnx
model.export(format="torchscript")  # best.torchscript
model.export(format="saved_model")  # best_saved_model/
```

TFLite export is called `litert` in recent Ultralytics releases and `tflite` in older ones. Check the export
table for the version you have.

ONNX and TorchScript exports carry the class names inside the file. TensorFlow exports usually do not: import
them from `labels.txt` or `data.yaml` in the form.

## Plain PyTorch: from a state_dict to TorchScript or ONNX

A `state_dict` holds weights but not the network, so the app cannot run it by itself. Build the model with your
own code, then export it:

```python
import torch

model = MyDetector()
model.load_state_dict(torch.load("weights.pt", weights_only=True))
model.eval()
example = torch.zeros(1, 3, 640, 640)

torch.jit.trace(model, example).save("detector.torchscript")
torch.onnx.export(model, (example,), "detector.onnx")
```

The outputs must match one of the layouts below.

If you cannot export, write an `adapter.py` from
[`backend/runtimes/fixtures/adapter_template.py`](backend/runtimes/fixtures/adapter_template.py).

## Keras to SavedModel

```python
import keras

model = keras.models.load_model("detector.keras")
model.export("detector_saved_model")
```

## Output layouts

| Layout | Output |
|---|---|
| YOLOv8 / 11 / 12 | `(1, 4 + classes, N)`: centre x, centre y, width, height, class scores |
| YOLO end to end | `(1, K, 6)`: x1, y1, x2, y2, score, class |
| YOLOv5 | `(1, N, 5 + classes)` with objectness |
| YOLOX | `(1, N, 5 + classes)`, grid offsets not applied |
| DETR family | logits `(1, Q, classes)` and boxes `(1, Q, 4)` |
| SSD | boxes, classes, scores and a count |

The app guesses the layout from the file. Check the guess: run the test step and look at the boxes. Wrong boxes
usually mean the layout, "boxes are 0 to 1", the colour order or the pixel scale is wrong.

## Trust

Some files can run code when they are loaded: Ultralytics and RF-DETR checkpoints, Keras files, and every
`adapter.py`. Only add files you made or got from someone you trust. The app asks you to confirm, records each
file's sha256 and stops using a model whose file changed until you confirm it again.

## model.yaml

**Export model.yaml** saves the description of a model. **Import model.yaml** in the form fills it in again, for
example on another computer.

---

AnnotationFlow is developed by [Abtin Zandi](https://github.com/Abtinz).
