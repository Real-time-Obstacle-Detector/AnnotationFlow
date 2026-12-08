"""`HFDetectorRunner` (rt-transformers): any `AutoModelForObjectDetection` folder loaded offline."""

from __future__ import annotations

from typing import Any

import numpy as np

from runtimes.datatypes import PredictParams, RawDetection, RunnerInfo
from runtimes.devices import select_torch_device, torch_availability
from runtimes.wrappers.base import FrameworkRunner, ModelLoadError, PredictError


class HFDetectorRunner(FrameworkRunner):
    """D-FINE, RT-DETR, DETR and other Transformers detectors. fp32 on cpu and mps, fp16 on cuda."""

    name = "hf_detector"
    formats = ("hf_detector",)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.model: Any = None
        self.processor: Any = None
        self.torch: Any = None
        self.device = "cpu"
        self.id_to_name: dict[int, str] = {}

    def load(self) -> RunnerInfo:
        """Load processor and model from the local folder (`local_files_only`) and warm up."""
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForObjectDetection
        except ImportError as error:
            raise ModelLoadError("transformers and torch are not installed in this runtime env") from error
        self.torch = torch
        selection = select_torch_device(self.requested_device, *torch_availability())
        self.device = selection.device
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        try:
            self.processor = AutoImageProcessor.from_pretrained(str(self.spec.path), local_files_only=True)
            self.model = AutoModelForObjectDetection.from_pretrained(
                str(self.spec.path), local_files_only=True, torch_dtype=dtype
            )
        except Exception as error:
            raise ModelLoadError(f"Transformers could not load '{self.spec.path.name}': {error}") from error
        self.model.to(self.device).eval()
        id2label = getattr(self.model.config, "id2label", {}) or {}
        self.id_to_name = {int(key): str(value) for key, value in id2label.items()}
        if self.class_names:
            self.id_to_name = dict(enumerate(self.class_names))
        else:
            self.class_names = [self.id_to_name[key] for key in sorted(self.id_to_name)]
        info = RunnerInfo(classes=self.class_names, input_size=[0, 0], device=self.device, fallback=selection.fallback)
        info.warmup_ms = self.warmup((640, 640))
        return info

    def name_for(self, class_id: int) -> str:
        """Names come from `config.id2label`, looked up by id."""
        return self.id_to_name.get(class_id, f"class_{class_id}")

    def class_ids_for(self, names: list[str] | None) -> tuple[int, ...] | None:
        """Map names to the model's label ids."""
        if not names:
            return None
        wanted = set(names)
        return tuple(key for key, name in self.id_to_name.items() if name in wanted)

    def predict(self, image: np.ndarray, params: PredictParams) -> list[RawDetection]:
        """Process the image, run the model and post-process with the processor's own function."""
        from PIL import Image

        torch = self.torch
        height, width = image.shape[:2]
        try:
            pil = Image.fromarray(image[:, :, ::-1])
            inputs = self.processor(images=pil, return_tensors="pt").to(self.device)
            if self.device == "cuda":
                inputs["pixel_values"] = inputs["pixel_values"].half()
            with torch.inference_mode():
                outputs = self.model(**inputs)
            result = self.processor.post_process_object_detection(
                outputs, threshold=params.conf, target_sizes=torch.tensor([[height, width]])
            )[0]
        except Exception as error:
            raise PredictError(f"Transformers predict failed: {error}") from error
        scores = result["scores"].float().cpu().numpy()
        labels = result["labels"].cpu().numpy().astype(np.int64)
        boxes = result["boxes"].float().cpu().numpy()
        keep = (
            np.ones(len(labels), dtype=bool)
            if params.class_ids is None
            else np.isin(labels, np.asarray(params.class_ids))
        )
        order = np.argsort(-scores[keep], kind="stable")[: params.max_det]
        return self.to_raw_boxes(boxes[keep][order], scores[keep][order], labels[keep][order])

    def close(self) -> None:
        """Drop the model."""
        self.model = None
        self.processor = None
