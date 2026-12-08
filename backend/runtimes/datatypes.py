"""Plain data types shared by the host, the runners and the decoders.

Everything here is dependency-light (numpy only) because it runs inside runtime envs,
which never import the `app` package.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class PrepMeta:
    """What preprocessing did to an image, so decoders can map boxes back to original pixels.

    A point `x_in` of the model input maps back with `(x_in - pad_x) / scale_x`; the same holds for y.
    """

    orig_w: int
    orig_h: int
    in_w: int
    in_h: int
    scale_x: float = 1.0
    scale_y: float = 1.0
    pad_x: float = 0.0
    pad_y: float = 0.0


@dataclass(frozen=True)
class PredictParams:
    """Per-call parameters (D26): confidence, NMS IoU, class filter and a detection cap."""

    conf: float = 0.25
    iou: float = 0.7
    max_det: int = 300
    class_ids: tuple[int, ...] | None = None


@dataclass(frozen=True)
class DecodeOptions:
    """Flags from `spec.output` and the loaded model that a decoder needs."""

    normalized: bool = False
    end_to_end: bool = False
    num_classes: int | None = None
    output_names: tuple[str, ...] = ()
    detr_activation: str = "auto"


@dataclass
class Decoded:
    """Decoder result in original-image pixels: `boxes` is `(n, 4)` xyxy, `scores` and `class_ids` are `(n,)`."""

    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.float32))
    scores: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    class_ids: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))

    def __len__(self) -> int:
        return int(self.scores.shape[0])


@dataclass(frozen=True)
class RawDetection:
    """One detection leaving a runner: original-image pixel xyxy, score, class id and class name."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int
    name: str


@dataclass
class RunnerInfo:
    """What `BaseRunner.load()` reports back to the worker."""

    classes: list[str]
    input_size: list[int]
    device: str
    warmup_ms: float = 0.0
    fallback: str | None = None
    extra: dict[str, object] = field(default_factory=dict)
