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
        self.id_to_name: dict[int, str] = {}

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
        if self.class_names:
            self.id_to_name = dict(enumerate(self.class_names))
        else:
            names = getattr(self.model, "class_names", None)
            if isinstance(names, dict):
                self.id_to_name = {int(key): str(value) for key, value in names.items()}
            elif names:
                self.id_to_name = dict(enumerate(str(n) for n in names))
            self.class_names = [self.id_to_name[key] for key in sorted(self.id_to_name)]
        if not self.id_to_name:
            raise ModelLoadError("the spec has no classes and RF-DETR did not expose class names")
        info = RunnerInfo(
            classes=self.class_names, input_size=[0, 0], device=selection.device, fallback=selection.fallback
        )
        info.warmup_ms = self.warmup((640, 640))
        return info

    def name_for(self, class_id: int) -> str:
        """Names are looked up by id because RF-DETR ids can start at 1 and have gaps."""
        return self.id_to_name.get(class_id, f"class_{class_id}")

    def class_ids_for(self, names: list[str] | None) -> tuple[int, ...] | None:
        """Map names to the library's own ids."""
        if not names:
            return None
        wanted = set(names)
        return tuple(key for key, name in self.id_to_name.items() if name in wanted)

    def predict(self, image: np.ndarray, params: PredictParams) -> list[RawDetection]:
        """Run `model.predict` on an RGB PIL image and read `supervision.Detections`."""
        from PIL import Image

        rgb = Image.fromarray(image[:, :, ::-1])
        try:
            detections = self.model.predict(rgb, threshold=params.conf)
        except Exception as error:
            raise PredictError(f"RF-DETR predict failed: {error}") from error
        ids = np.asarray(detections.class_id, dtype=np.int64)
        keep = np.ones(len(ids), dtype=bool) if params.class_ids is None else np.isin(ids, np.asarray(params.class_ids))
        order = np.argsort(-np.asarray(detections.confidence)[keep], kind="stable")[: params.max_det]
        xyxy = np.asarray(detections.xyxy)[keep][order]
        return self.to_raw_boxes(xyxy, np.asarray(detections.confidence)[keep][order], ids[keep][order])

    def close(self) -> None:
        """Drop the model."""
        self.model = None
