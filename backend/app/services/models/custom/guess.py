"""Output-layout auto-detection (CM-04, DECODERS.md "Auto-detection"): which decoder fits these output tensors.

The guess is always shown to the user for confirmation (D22); `confidence` says how sure we are.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any, Literal

Confidence = Literal["certain", "likely", "unknown"]
YOLOX_STRIDES = (8, 16, 32)


@dataclass(frozen=True)
class Guess:
    """A suggested decoder with the flags that go with it."""

    layout: str | None
    normalized_boxes: bool = False
    end_to_end: bool = False
    confidence: Confidence = "unknown"
    reason: str = ""


def parse_names(raw: Any) -> list[str]:
    """Parse class names from Ultralytics metadata text (`{0: 'a', 1: 'b'}`) or an existing list/dict."""
    value = raw
    if isinstance(raw, str):
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return []
    if isinstance(value, dict):
        try:
            return [str(value[key]) for key in sorted(value, key=int)]
        except (TypeError, ValueError):
            return [str(value[key]) for key in sorted(value, key=str)]
    if isinstance(value, (list, tuple)):
        return [str(name) for name in value]
    return []


def yolox_rows(height: int, width: int) -> int:
    """Number of prediction rows a YOLOX head produces for an input size (strides 8, 16, 32)."""
    return sum((height // s) * (width // s) for s in YOLOX_STRIDES)


def _ints(shape: list[Any]) -> list[int | None]:
    """Dimensions as ints, with `None` for dynamic ones."""
    return [dim if isinstance(dim, int) and dim > 0 else None for dim in shape]


def guess_output(
    outputs: list[dict[str, Any]],
    metadata: dict[str, Any],
    fmt: str,
    num_classes: int | None,
    input_hw: tuple[int, int] | None,
) -> Guess:
    """Guess the decoder for a model.

    Args:
        outputs: Output tensors as `{name, shape}` dicts (shape entries may be strings for dynamic dims).
        metadata: Model metadata (`names`, `stride`, `model_type`, ...).
        fmt: Spec format; TFLite defaults to normalised boxes (ROD Android exports).
        num_classes: Known class count, or `None`.
        input_hw: Input `(height, width)` when known.
    """
    names_lower = [str(o.get("name", "")).lower() for o in outputs]
    ultralytics = "names" in metadata and "stride" in metadata
    normalized = fmt in ("tflite", "tf_savedmodel", "keras")
    if len(outputs) >= 2:
        shapes = [_ints(list(o.get("shape", []))) for o in outputs]
        if (
            any("num_detections" in n or "num_dets" in n or n.endswith("count") for n in names_lower)
            or len(outputs) == 4
        ):
            return Guess(
                "ssd", True, False, "likely", "four outputs with a detection count look like SSD post-processing"
            )
        has_boxes = any(shape and shape[-1] == 4 for shape in shapes)
        if has_boxes and any("logit" in n or "pred_boxes" in n or "boxes" in n for n in names_lower):
            return Guess("detr", True, False, "likely", "logits and boxes outputs look like a DETR family model")
        if has_boxes:
            return Guess("detr", True, False, "likely", "two outputs, one ending in 4, look like logits and boxes")
        return Guess(None, normalized, False, "unknown", "several outputs that match no known layout")
    if not outputs:
        # TorchScript does not expose output shapes; an Ultralytics export says what its head is.
        if "stride" in metadata:
            end_to_end = str(metadata.get("end2end")) == "True"
            layout = "yolo_e2e" if end_to_end else "yolo_v8"
            return Guess(layout, normalized, end_to_end, "likely", "the metadata of an Ultralytics export")
        return Guess(None)
    shape = _ints(list(outputs[0].get("shape", [])))
    if len(shape) == 2:
        shape = [1, *shape]
    if len(shape) != 3:
        return Guess(None, normalized, False, "unknown", f"cannot interpret an output of rank {len(shape)}")
    _, a, b = shape
    if b == 6 and (a is None or a != 6):
        sure: Confidence = "certain" if ultralytics else "likely"
        return Guess("yolo_e2e", normalized, True, sure, "(1, K, 6) is x1, y1, x2, y2, score, class")
    if a is None or b is None:
        return Guess("yolo_v8", normalized, False, "unknown", "dynamic output size; assuming the Ultralytics layout")
    channels_first = a < b
    channels, rows = (a, b) if channels_first else (b, a)
    if channels_first:
        if num_classes is None or channels == 4 + num_classes:
            return Guess(
                "yolo_v8",
                normalized,
                False,
                "certain" if ultralytics else "likely",
                "(1, 4+nc, N) boxes then class scores",
            )
        return Guess("yolo_v8", normalized, False, "unknown", "the channel count does not match the class count")
    # (1, N, C): either a transposed v8 export, YOLOv5 or YOLOX
    if num_classes is not None and channels == 4 + num_classes:
        return Guess("yolo_v8", normalized, False, "likely", "(1, N, 4+nc) is a transposed Ultralytics export")
    if input_hw and rows == yolox_rows(*input_hw) and (num_classes is None or channels == 5 + num_classes):
        return Guess("yolox", False, False, "likely", "the row count matches a YOLOX grid; confirm it")
    if num_classes is None or channels == 5 + num_classes:
        return Guess("yolo_v5", normalized, False, "likely", "(1, N, 5+nc) with objectness")
    return Guess(None, normalized, False, "unknown", "the channel count does not match the class count")
