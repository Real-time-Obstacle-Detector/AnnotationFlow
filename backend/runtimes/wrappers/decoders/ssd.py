"""Decoder of TF Object Detection API / MediaPipe style SSD outputs."""

from __future__ import annotations

import numpy as np

from runtimes.datatypes import Decoded, DecodeOptions, PredictParams, PrepMeta
from runtimes.wrappers.decoders.common import finish


def _pick(outputs: list[np.ndarray], names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray, int | None]:
    """Return `(boxes, classes, scores, count)` by output name when possible, else by the documented order."""
    by_name = {name.lower(): out for name, out in zip(names, outputs, strict=False)}

    def find(*keys: str) -> np.ndarray | None:
        for name, out in by_name.items():
            if any(key in name for key in keys):
                return out
        return None

    boxes, classes, scores, count = find("box"), find("class"), find("score"), find("num", "count")
    if boxes is None or classes is None or scores is None:
        if len(outputs) < 3:
            raise ValueError("ssd needs boxes, classes and scores outputs")
        boxes, classes, scores = outputs[0], outputs[1], outputs[2]
        count = outputs[3] if len(outputs) > 3 else None
    total = int(np.asarray(count).reshape(-1)[0]) if count is not None else None
    return boxes.reshape(-1, 4), classes.reshape(-1), scores.reshape(-1), total


def decode_ssd(outputs: list[np.ndarray], meta: PrepMeta, params: PredictParams, opts: DecodeOptions) -> Decoded:
    """Boxes are `ymin, xmin, ymax, xmax` normalised to 0..1; classes and scores are separate tensors.

    Detections beyond `num_detections` (when given) are ignored. No NMS: SSD models do it inside.
    """
    boxes, classes, scores, count = _pick(outputs, opts.output_names)
    if count is not None:
        boxes, classes, scores = boxes[:count], classes[:count], scores[:count]
    xyxy = np.stack(
        [boxes[:, 1] * meta.in_w, boxes[:, 0] * meta.in_h, boxes[:, 3] * meta.in_w, boxes[:, 2] * meta.in_h], axis=1
    )
    return finish(
        xyxy.astype(np.float32), scores.astype(np.float32), classes.astype(np.int64), meta, params, nms_needed=False
    )
