"""Open-vocabulary runners (rt-transformers, D15): Grounding DINO, OWLv2 and Florence-2.

The spec's class names are the user's text prompts; every detection is reported under one of them. All load a
local folder offline with native Transformers classes (no code from the model repository is run).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from runtimes.datatypes import PredictParams, RawDetection, RunnerInfo
from runtimes.devices import select_torch_device, torch_availability
from runtimes.wrappers.base import FrameworkRunner, ModelLoadError, PredictError
from runtimes.wrappers.decoders.nms import class_wise_nms

FLORENCE_TASK = "<OPEN_VOCABULARY_DETECTION>"


def match_prompt(phrase: str, prompts: list[str]) -> int | None:
    """The prompt a returned phrase belongs to: exact match first, then the longest overlapping one."""
    cleaned = phrase.strip().strip(".").strip().lower()
    if not cleaned:
        return None
    lowered = [p.strip().lower() for p in prompts]
    if cleaned in lowered:
        return lowered.index(cleaned)
    overlapping = [i for i, p in enumerate(lowered) if p in cleaned or cleaned in p]
    return max(overlapping, key=lambda i: len(lowered[i])) if overlapping else None


class OpenVocabRunner(FrameworkRunner):
    """Shared loading, vocabulary and result handling."""

    model_class = "AutoModelForZeroShotObjectDetection"
    processor_class = "AutoProcessor"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.model: Any = None
        self.processor: Any = None
        self.torch: Any = None
        self.device = "cpu"

    def load(self) -> RunnerInfo:
        """Load processor and model from the local folder and warm up."""
        try:
            import torch
            import transformers
        except ImportError as error:
            raise ModelLoadError("transformers and torch are not installed in this runtime env") from error
        if not self.class_names:
            raise ModelLoadError("an open-vocabulary model needs at least one text prompt")
        self.torch = torch
        selection = select_torch_device(self.requested_device, *torch_availability())
        self.device = selection.device
        try:
            self.processor = getattr(transformers, self.processor_class).from_pretrained(
                str(self.spec.path), local_files_only=True
            )
            self.model = getattr(transformers, self.model_class).from_pretrained(
                str(self.spec.path), local_files_only=True
            )
        except Exception as error:
            raise ModelLoadError(f"Transformers could not load '{self.spec.path.name}': {error}") from error
        self.model.to(self.device).eval()
        info = RunnerInfo(classes=self.class_names, input_size=[0, 0], device=self.device, fallback=selection.fallback)
        info.warmup_ms = self.warmup((640, 640))
        return info

    def set_vocabulary(self, prompts: list[str]) -> None:
        """Replace the prompts."""
        self.class_names = list(prompts)

    def detect(self, image: Any, size: tuple[int, int], params: PredictParams) -> list[tuple[list[float], float, int]]:
        """`(box, score, prompt index)` rows for an RGB PIL image of `size` = (height, width)."""
        raise NotImplementedError

    def predict(self, image: np.ndarray, params: PredictParams) -> list[RawDetection]:
        """Run the model, keep the wanted prompts, apply class-wise NMS and clip to the image."""
        from PIL import Image

        height, width = image.shape[:2]
        try:
            rows = self.detect(Image.fromarray(image[:, :, ::-1]), (height, width), params)
        except Exception as error:
            raise PredictError(f"{self.name} predict failed: {error}") from error
        if params.class_ids is not None:
            rows = [row for row in rows if row[2] in params.class_ids]
        if not rows:
            return []
        boxes = np.clip(np.asarray([r[0] for r in rows], np.float32), 0, [width, height, width, height])
        scores = np.asarray([r[1] for r in rows], np.float32)
        ids = np.asarray([r[2] for r in rows], np.int64)
        keep = class_wise_nms(boxes, scores, ids, params.iou, params.max_det)
        return self.to_raw_boxes(boxes[keep], scores[keep], ids[keep])

    def close(self) -> None:
        """Drop the model."""
        self.model = None
        self.processor = None


class GroundingDinoRunner(OpenVocabRunner):
    """Grounding DINO: all prompts in one pass; returned phrases are mapped back to the prompts."""

    name = "grounding_dino"
    formats = ("hf_grounding_dino",)

    def detect(self, image: Any, size: tuple[int, int], params: PredictParams) -> list[tuple[list[float], float, int]]:
        """Box confidence is `params.conf`; the text threshold comes from the spec."""
        inputs = self.processor(images=image, text=[[p.lower() for p in self.class_names]], return_tensors="pt")
        inputs = inputs.to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=params.conf,
            text_threshold=float(self.spec.extra.get("text_threshold", 0.25)),
            target_sizes=[size],
        )[0]
        phrases = result.get("text_labels", result.get("labels"))
        rows = []
        for box, score, phrase in zip(result["boxes"].tolist(), result["scores"].tolist(), phrases, strict=True):
            index = match_prompt(str(phrase), self.class_names)
            if index is not None:
                rows.append((box, float(score), index))
        return rows


class Owlv2Runner(OpenVocabRunner):
    """OWLv2: one text query per prompt."""

    name = "owlv2"
    formats = ("hf_owlv2",)
    model_class = "Owlv2ForObjectDetection"
    processor_class = "Owlv2Processor"

    def detect(self, image: Any, size: tuple[int, int], params: PredictParams) -> list[tuple[list[float], float, int]]:
        """The processor pads to a square and scales boxes back to it, so the original size is the target."""
        inputs = self.processor(
            text=[[f"a photo of a {p}" for p in self.class_names]], images=image, return_tensors="pt"
        ).to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            outputs=outputs, threshold=params.conf, target_sizes=self.torch.tensor([size])
        )[0]
        return [
            (box, float(score), int(label))
            for box, score, label in zip(
                result["boxes"].tolist(), result["scores"].tolist(), result["labels"].tolist(), strict=True
            )
        ]


class Florence2Runner(OpenVocabRunner):
    """Florence-2: one generation per prompt. It reports no confidence, so every box scores 1.0."""

    name = "florence2"
    formats = ("hf_florence2",)
    model_class = "Florence2ForConditionalGeneration"

    def detect(self, image: Any, size: tuple[int, int], params: PredictParams) -> list[tuple[list[float], float, int]]:
        """Ask for each prompt on its own so every box maps to exactly one prompt."""
        rows = []
        for index, prompt in enumerate(self.class_names):
            if params.class_ids is not None and index not in params.class_ids:
                continue
            inputs = self.processor(text=FLORENCE_TASK + prompt, images=image, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                ids = self.model.generate(**inputs, max_new_tokens=256, num_beams=1, do_sample=False)
            text = self.processor.batch_decode(ids, skip_special_tokens=False)[0]
            parsed = self.processor.post_process_generation(text, task=FLORENCE_TASK, image_size=(size[1], size[0]))
            rows += [(list(box), 1.0, index) for box in parsed.get(FLORENCE_TASK, {}).get("bboxes", [])]
        return rows
