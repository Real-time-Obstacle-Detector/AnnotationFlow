"""`UltralyticsRunner` (rt-torch): the Ultralytics library does preprocessing, NMS and scaling itself."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np

from runtimes.datatypes import PredictParams, RawDetection, RunnerInfo
from runtimes.devices import select_torch_device, torch_availability
from runtimes.wrappers.base import FrameworkRunner, ModelLoadError, PredictError


class UltralyticsRunner(FrameworkRunner):
    """Loads an Ultralytics `.pt` checkpoint (YOLOv5u, v8, 11, 12, 26 and relatives) from a local file."""

    name = "ultralytics"
    formats = ("ultralytics_pt",)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.model: Any = None
        self.device = "cpu"

    def load(self) -> RunnerInfo:
        """Load the checkpoint (no downloads, no telemetry) and warm up."""
        try:
            from ultralytics import YOLO, settings
        except ImportError as error:
            raise ModelLoadError("ultralytics is not installed in this runtime env") from error
        try:
            settings.update({"sync": False})  # no telemetry
            if self.spec.extra.get("open_vocab"):
                # Text encoders are catalog files beside the weights; Ultralytics looks in `weights_dir` first.
                settings.update({"weights_dir": str(self.spec.path.parent)})
            self.model = YOLO(str(self.spec.path))
        except Exception as error:
            raise ModelLoadError(f"Ultralytics could not load '{self.spec.path.name}': {error}") from error
        selection = select_torch_device(self.requested_device, *torch_availability())
        self.device = selection.device
        if self.spec.extra.get("open_vocab"):
            if not self.class_names:
                raise ModelLoadError("an open-vocabulary model needs at least one text prompt")
            self.set_vocabulary(self.class_names)
        else:
            names = self.model.names
            library_names = (
                [str(names[key]) for key in sorted(names)] if isinstance(names, dict) else [str(n) for n in names]
            )
            self.class_names = self.class_names or library_names
        info = RunnerInfo(
            classes=self.class_names, input_size=[640, 640], device=self.device, fallback=selection.fallback
        )
        info.warmup_ms = self.warmup((640, 640))
        return info

    def set_vocabulary(self, prompts: list[str]) -> None:
        """Set the text prompts of a YOLO-World or YOLOE checkpoint."""
        if not self.spec.extra.get("open_vocab"):
            super().set_vocabulary(prompts)
        try:
            self.model.set_classes(list(prompts))
        except Exception as error:
            raise ModelLoadError(f"the text prompts could not be encoded: {error}") from error
        self.class_names = list(prompts)

    def export_onnx(self, out_dir: Path, opset: int | None, imgsz: int | None) -> dict[str, Any]:
        """Export a copy of the checkpoint; the original folder is never written to."""
        from ultralytics import YOLO

        copy = out_dir / self.spec.path.name
        shutil.copy2(self.spec.path, copy)
        options: dict[str, Any] = {"format": "onnx", "imgsz": imgsz or 640, "device": "cpu"}
        if opset:
            options["opset"] = opset
        try:
            exported = YOLO(str(copy)).export(**options)
        except Exception as error:
            raise ModelLoadError(f"Ultralytics could not export the model: {error}") from error
        finally:
            copy.unlink(missing_ok=True)
        return {"path": str(exported), "spec": {}}

    def predict(self, image: np.ndarray, params: PredictParams) -> list[RawDetection]:
        """Run `model.predict` on a BGR array and convert `r.boxes` to detections."""
        if params.class_ids is not None and not params.class_ids:
            return []
        try:
            result = self.model.predict(
                image,
                conf=params.conf,
                iou=params.iou,
                classes=list(params.class_ids) if params.class_ids is not None else None,
                max_det=params.max_det,
                device=self.device,
                verbose=False,
            )[0]
        except Exception as error:
            raise PredictError(f"Ultralytics predict failed: {error}") from error
        boxes = result.boxes
        return self.to_raw_boxes(
            boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy().astype(np.int64)
        )

    def close(self) -> None:
        """Drop the model."""
        self.model = None
