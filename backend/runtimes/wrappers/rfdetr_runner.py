"""`RFDETRRunner` (rt-torch): RF-DETR fine-tuned or released checkpoints loaded from a local `.pth` file."""

from __future__ import annotations

from typing import Any

import numpy as np

from runtimes.datatypes import PredictParams, RawDetection, RunnerInfo
from runtimes.devices import select_torch_device, torch_availability
from runtimes.wrappers.base import FrameworkRunner, ModelLoadError, PredictError

VARIANTS = {
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "medium": "RFDETRMedium",
    "base": "RFDETRBase",
    "large": "RFDETRLarge",
}


class RFDETRRunner(FrameworkRunner):
    """Loads `RFDETR<Variant>(pretrain_weights=<local path>)`; the package is never allowed to download weights."""

    name = "rfdetr"
    formats = ("rfdetr",)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.model: Any = None

    def load(self) -> RunnerInfo:
        """Build the variant named by `spec.extra["variant"]` (default `base`) and warm up."""
        variant = str(self.spec.extra.get("variant", "base")).lower()
        if variant not in VARIANTS:
            raise ModelLoadError(f"unknown RF-DETR variant '{variant}'; expected one of {sorted(VARIANTS)}")
        try:
            import rfdetr
        except ImportError as error:
            raise ModelLoadError("rfdetr is not installed in this runtime env") from error
        selection = select_torch_device(self.requested_device, *torch_availability())
        kwargs: dict[str, Any] = {"pretrain_weights": str(self.spec.path), "device": selection.device}
        if self.class_names:
            kwargs["num_classes"] = len(self.class_names)
        try:
            self.model = getattr(rfdetr, VARIANTS[variant])(**kwargs)
        except Exception as error:
            raise ModelLoadError(f"RF-DETR could not load '{self.spec.path.name}': {error}") from error
        if not self.class_names:
            names = getattr(self.model, "class_names", None)
            if isinstance(names, dict):
                names = [names[key] for key in sorted(names)]
            self.class_names = [str(name) for name in names or []]
        if not self.class_names:
            raise ModelLoadError("the spec has no classes and RF-DETR did not expose class names")
        info = RunnerInfo(
            classes=self.class_names, input_size=[0, 0], device=selection.device, fallback=selection.fallback
        )
        info.warmup_ms = self.warmup((640, 640))
        return info

    def _positions(self, detections: Any) -> np.ndarray:
        """Each detection as a position in `class_names`.

        RF-DETR's own ids are not positions (COCO ids start at 1 and have gaps), so the name the library gives
        each detection decides. A checkpoint whose names the user renamed falls back to the numeric id.
        """
        ids = np.asarray(detections.class_id, dtype=np.int64).copy()
        names = (getattr(detections, "data", None) or {}).get("class_name")
        if names is None:
            return ids
        position = {name: index for index, name in enumerate(self.class_names)}
        return np.asarray(
            [position.get(str(name), int(raw)) for name, raw in zip(names, ids, strict=True)], dtype=np.int64
        )

    def predict(self, image: np.ndarray, params: PredictParams) -> list[RawDetection]:
        """Run `model.predict` on an RGB PIL image and read `supervision.Detections`."""
        from PIL import Image

        rgb = Image.fromarray(image[:, :, ::-1])
        try:
            detections = self.model.predict(rgb, threshold=params.conf)
        except Exception as error:
            raise PredictError(f"RF-DETR predict failed: {error}") from error
        ids = self._positions(detections)
        keep = np.ones(len(ids), dtype=bool) if params.class_ids is None else np.isin(ids, np.asarray(params.class_ids))
        order = np.argsort(-np.asarray(detections.confidence)[keep], kind="stable")[: params.max_det]
        xyxy = np.asarray(detections.xyxy)[keep][order]
        return self.to_raw_boxes(xyxy, np.asarray(detections.confidence)[keep][order], ids[keep][order])

    def close(self) -> None:
        """Drop the model."""
        self.model = None
