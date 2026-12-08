"""`SamRefiner` (rt-transformers): SAM 2.1 turns each detected box into a mask and returns the mask's box.

It is not a detector. The worker decides whether to accept a refined box (it must overlap the original).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from runtimes.datatypes import PredictParams, RawDetection, RunnerInfo
from runtimes.devices import select_torch_device, torch_availability
from runtimes.wrappers.base import BaseRunner, ModelLoadError, PredictError, UnsupportedOperation

BATCH = 32


def mask_box(mask: np.ndarray) -> list[float] | None:
    """Tight `[x1, y1, x2, y2]` around the true pixels, or `None` for an empty mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


class SamRefiner(BaseRunner):
    """Box prompts in, mask bounding boxes out."""

    name = "sam2"
    formats = ("hf_sam2",)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.model: Any = None
        self.processor: Any = None
        self.torch: Any = None
        self.device = "cpu"

    def load(self) -> RunnerInfo:
        """Load SAM 2.1 from the local folder."""
        try:
            import torch
            from transformers import Sam2Model, Sam2Processor
        except ImportError as error:
            raise ModelLoadError("transformers and torch are not installed in this runtime env") from error
        self.torch = torch
        selection = select_torch_device(self.requested_device, *torch_availability())
        self.device = selection.device
        try:
            self.processor = Sam2Processor.from_pretrained(str(self.spec.path), local_files_only=True)
            self.model = Sam2Model.from_pretrained(str(self.spec.path), local_files_only=True)
        except Exception as error:
            raise ModelLoadError(f"Transformers could not load '{self.spec.path.name}': {error}") from error
        self.model.to(self.device).eval()
        return RunnerInfo(classes=[], input_size=[0, 0], device=self.device, fallback=selection.fallback)

    def predict(self, image: np.ndarray, params: PredictParams) -> list[RawDetection]:
        """SAM does not detect on its own."""
        raise UnsupportedOperation("SAM refines boxes; it does not detect objects")

    def refine(self, image: np.ndarray, boxes: list[list[float]]) -> list[list[float] | None]:
        """One refined box (or `None` for an empty mask) for each input box, in order."""
        from PIL import Image

        rgb = Image.fromarray(image[:, :, ::-1])
        torch = self.torch
        refined: list[list[float] | None] = []
        try:
            for start in range(0, len(boxes), BATCH):
                inputs = self.processor(images=rgb, input_boxes=[boxes[start : start + BATCH]], return_tensors="pt")
                inputs = inputs.to(self.device)
                with torch.inference_mode():
                    outputs = self.model(**inputs, multimask_output=False)
                masks = self.processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0]
                refined += [mask_box(mask[0].numpy()) for mask in masks]
        except Exception as error:
            raise PredictError(f"SAM refinement failed: {error}") from error
        return refined

    def close(self) -> None:
        """Drop the model."""
        self.model = None
        self.processor = None
