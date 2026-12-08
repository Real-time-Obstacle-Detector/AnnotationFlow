"""Template `adapter.py` (contract v1) with a torchvision Faster R-CNN example.

Copy this file, change `build`, `classes` and `predict` for your own network, then register it as
"PyTorch (custom code)". The app runs this file only inside the rt-torch runtime, only after you confirmed its
sha256, and only the packages of rt-torch (`torch`, `torchvision`, `numpy`, `opencv`) can be imported.
"""

from pathlib import Path

import numpy as np

NUM_CLASSES = 3  # background + two object classes; edit to match your checkpoint
CLASS_NAMES = ["person", "stairs"]


def build(weights_path: Path, device: str) -> object:
    """Create the model, load the weights, move it to `device`, set eval() and return it."""
    import torch
    import torchvision

    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=None, weights_backbone=None, num_classes=NUM_CLASSES
    )
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


def classes() -> list[str]:
    """Class names in id order (id 0 is the first name; the background class is handled in `predict`)."""
    return CLASS_NAMES


def predict(model: object, image_bgr: np.ndarray, conf: float) -> list[tuple[float, float, float, float, float, int]]:
    """Return `(x1, y1, x2, y2, score, class_id)` in ORIGINAL image pixels. NMS is applied after by the app."""
    import torch

    rgb = image_bgr[:, :, ::-1].astype(np.float32) / 255.0
    tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).to(next(model.parameters()).device)  # type: ignore[attr-defined]
    with torch.inference_mode():
        result = model([tensor])[0]  # type: ignore[operator]
    rows = []
    for box, score, label in zip(
        result["boxes"].cpu().numpy(), result["scores"].cpu().numpy(), result["labels"].cpu().numpy(), strict=True
    ):
        if score >= conf and label >= 1:
            rows.append((float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(score), int(label) - 1))
    return rows
