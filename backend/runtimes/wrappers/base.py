"""Runner base classes: `BaseRunner`, `TensorRunner` (tensors + decoder) and `FrameworkRunner` (library does it all).

Runners run only inside runtime hosts. They receive a BGR uint8 image and return boxes in original-image
pixels; class filtering, confidence and NMS happen inside (decoders or the library) so the worker only has
to clip and finalise. See docs: 05-model-wrappers/ARCHITECTURE section 2.
"""

from __future__ import annotations

import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from runtimes import protocol
from runtimes.datatypes import DecodeOptions, PredictParams, PrepMeta, RawDetection, RunnerInfo
from runtimes.spec import RuntimeSpec
from runtimes.wrappers.decoders import get_decoder
from runtimes.wrappers.preprocess import prepare


class RunnerError(Exception):
    """Base of runner failures; `code` is the protocol error code sent to the worker."""

    code: ClassVar[str] = protocol.LOAD_FAILED


class ModelLoadError(RunnerError):
    """The file, the format or a needed package is wrong, or an op is missing."""

    code = protocol.LOAD_FAILED


class UnsupportedOperation(RunnerError):
    """The runner does not implement the requested operation (for example `set_vocabulary` on a closed-set model)."""

    code = protocol.UNSUPPORTED_FORMAT


class DeviceUnavailable(RunnerError):
    """The requested device cannot be used and no fallback is allowed."""

    code = protocol.DEVICE_UNAVAILABLE


class PredictError(RunnerError):
    """Inference failed for one image."""

    code = protocol.PREDICT_FAILED


def log_to_stderr(message: str) -> None:
    """Default logger: the host writes logs to stderr only (stdout is protocol-only)."""
    print(message, file=sys.stderr, flush=True)


class BaseRunner(ABC):
    """Loads one model and turns images into detections."""

    name: ClassVar[str] = "base"
    formats: ClassVar[tuple[str, ...]] = ()

    def __init__(self, spec: RuntimeSpec, device: str, log: Callable[[str], None] = log_to_stderr) -> None:
        self.spec = spec
        self.requested_device = device
        self.log = log
        self.class_names: list[str] = list(spec.classes or [])

    @abstractmethod
    def load(self) -> RunnerInfo:
        """Load weights, warm up once and return classes, input size and the device actually used."""

    @abstractmethod
    def predict(self, image: np.ndarray, params: PredictParams) -> list[RawDetection]:
        """Run on a BGR uint8 `HxWx3` image; return boxes in original-image pixels."""

    def refine(self, image: np.ndarray, boxes: list[list[float]]) -> list[list[float] | None]:
        """Segment-assist runners only: tighten boxes."""
        raise UnsupportedOperation(f"{self.name} cannot refine boxes")

    def export_onnx(self, out_dir: Path, opset: int | None, imgsz: int | None) -> dict[str, Any]:
        """Write an ONNX copy of the model into `out_dir`.

        Returns:
            `{"path": file, "spec": {...}}` where `spec` holds the `input`/`output` blocks the file needs, or
            is empty when the file describes itself.
        """
        raise UnsupportedOperation(f"{self.name} models cannot be exported to ONNX")

    def set_vocabulary(self, prompts: list[str]) -> None:
        """Open-vocabulary runners only."""
        raise UnsupportedOperation(f"{self.name} is a closed-set runner and has no vocabulary")

    def close(self) -> None:  # noqa: B027 - optional hook, most runners just drop their model
        """Release the model."""

    def name_for(self, class_id: int) -> str:
        """Class name of an id, with a stable fallback for ids outside the list."""
        return self.class_names[class_id] if 0 <= class_id < len(self.class_names) else f"class_{class_id}"

    def class_ids_for(self, names: list[str] | None) -> tuple[int, ...] | None:
        """Map class names to ids (`None` means no filter; unknown names are ignored)."""
        if not names:
            return None
        wanted = set(names)
        return tuple(index for index, name in enumerate(self.class_names) if name in wanted)

    def warmup(self, image_size: tuple[int, int]) -> float:
        """Run one blank prediction and return its duration in milliseconds."""
        started = time.perf_counter()
        blank = np.zeros((image_size[0], image_size[1], 3), dtype=np.uint8)
        self.predict(blank, PredictParams(conf=0.99))
        return (time.perf_counter() - started) * 1000


class TensorRunner(BaseRunner):
    """Base of runners with raw tensor outputs: preprocess, forward, decode, name the classes."""

    def decode_options(self) -> DecodeOptions:
        """Decoder flags from the spec and the loaded model."""
        out = self.spec.output
        return DecodeOptions(
            normalized=out.normalized_boxes,
            end_to_end=out.end_to_end,
            num_classes=len(self.class_names) or None,
            output_names=self.output_names(),
        )

    def output_names(self) -> tuple[str, ...]:
        """Names of the model outputs, when the framework has them (used by the DETR and SSD decoders)."""
        return ()

    @abstractmethod
    def forward(self, batch: np.ndarray) -> list[np.ndarray]:
        """Run the network on a prepared batch and return the output tensors in declared order."""

    def predict(self, image: np.ndarray, params: PredictParams) -> list[RawDetection]:
        """Template method: preprocess, forward, decode, map class ids to names."""
        batch, meta = self.prepare(image)
        outputs = self.forward(batch)
        return self.to_raw(outputs, meta, params)

    def prepare(self, image: np.ndarray) -> tuple[np.ndarray, PrepMeta]:
        """Preprocess one image with the spec's input block."""
        return prepare(image, self.spec.input)

    def to_raw(self, outputs: list[np.ndarray], meta: PrepMeta, params: PredictParams) -> list[RawDetection]:
        """Decode tensors and convert to `RawDetection` with class names."""
        decoder = get_decoder(self.spec.output.layout)
        decoded = decoder(outputs, meta, params, self.decode_options())
        return [
            RawDetection(
                float(box[0]),
                float(box[1]),
                float(box[2]),
                float(box[3]),
                float(score),
                int(cls),
                self.name_for(int(cls)),
            )
            for box, score, cls in zip(decoded.boxes, decoded.scores, decoded.class_ids, strict=True)
        ]


class FrameworkRunner(BaseRunner):
    """Base of runners whose library already does preprocessing and post-processing."""

    def to_raw_boxes(self, xyxy: np.ndarray, scores: np.ndarray, class_ids: np.ndarray) -> list[RawDetection]:
        """Convert library arrays to `RawDetection` rows."""
        return [
            RawDetection(
                float(box[0]),
                float(box[1]),
                float(box[2]),
                float(box[3]),
                float(score),
                int(cls),
                self.name_for(int(cls)),
            )
            for box, score, cls in zip(xyxy, scores, class_ids, strict=True)
        ]
