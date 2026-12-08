"""`UltralyticsRunner` (rt-torch): the Ultralytics library does preprocessing, NMS and scaling itself."""

from __future__ import annotations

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
            self.model = YOLO(str(self.spec.path))
        except Exception as error:
            raise ModelLoadError(f"Ultralytics could not load '{self.spec.path.name}': {error}") from error
        selection = select_torch_device(self.requested_device, *torch_availability())
        self.device = selection.device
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
