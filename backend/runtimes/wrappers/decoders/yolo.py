"""Decoders of the YOLO family: `yolo_v8`, `yolo_e2e`, `yolo_v5` and `yolox`."""

from __future__ import annotations

import numpy as np

from runtimes.datatypes import Decoded, DecodeOptions, PredictParams, PrepMeta
from runtimes.wrappers.decoders.common import (
    cxcywh_to_xyxy,
    finish,
    squeeze_batch,
    to_input_pixels,
)

YOLOX_STRIDES = (8, 16, 32)


def _as_rows(tensor: np.ndarray, channels_hint: int | None) -> np.ndarray:
    """Return a `(N, C)` array from `(1, C, N)` or `(1, N, C)` (the smaller dimension is the channel axis).

    When the class count is known, `C = channels_hint` decides; otherwise the smaller side is taken as channels.
    """
    data = squeeze_batch(tensor).astype(np.float32, copy=False)
    if data.ndim != 2:
        raise ValueError(f"expected a 2D tensor after dropping the batch, got shape {tensor.shape}")
    rows, cols = data.shape
    if channels_hint is not None and channels_hint in (rows, cols):
        return data.T if rows == channels_hint and cols != channels_hint else data
    return data.T if rows < cols else data


def decode_yolo_v8(outputs: list[np.ndarray], meta: PrepMeta, params: PredictParams, opts: DecodeOptions) -> Decoded:
    """`(1, 4+nc, N)` or `(1, N, 4+nc)`: cx,cy,w,h then class scores; score is the best class; class-wise NMS."""
    hint = opts.num_classes + 4 if opts.num_classes else None
    rows = _as_rows(outputs[0], hint)
    boxes = to_input_pixels(cxcywh_to_xyxy(rows[:, :4]), meta, opts)
    class_scores = rows[:, 4:]
    class_ids = class_scores.argmax(axis=1)
    scores = class_scores[np.arange(len(class_ids)), class_ids]
    return finish(boxes, scores, class_ids, meta, params, nms_needed=True)


def decode_yolo_e2e(outputs: list[np.ndarray], meta: PrepMeta, params: PredictParams, opts: DecodeOptions) -> Decoded:
    """`(1, K, 6)`: x1,y1,x2,y2,score,class. Threshold only; padded zero rows have score 0 and fall away."""
    data = squeeze_batch(outputs[0]).astype(np.float32, copy=False)
    if data.ndim != 2 or data.shape[1] != 6:
        raise ValueError(f"yolo_e2e expects (1, K, 6), got {outputs[0].shape}")
    boxes = to_input_pixels(data[:, :4], meta, opts)
    return finish(boxes, data[:, 4], data[:, 5].astype(np.int64), meta, params, nms_needed=False)


def decode_yolo_v5(outputs: list[np.ndarray], meta: PrepMeta, params: PredictParams, opts: DecodeOptions) -> Decoded:
    """`(1, N, 5+nc)`: cx,cy,w,h,objectness then class probabilities; score = objectness x class; class-wise NMS."""
    data = squeeze_batch(outputs[0]).astype(np.float32, copy=False)
    boxes = to_input_pixels(cxcywh_to_xyxy(data[:, :4]), meta, opts)
    class_probs = data[:, 5:] * data[:, 4:5]
    class_ids = class_probs.argmax(axis=1)
    scores = class_probs[np.arange(len(class_ids)), class_ids]
    return finish(boxes, scores, class_ids, meta, params, nms_needed=True)


def yolox_grid(in_h: int, in_w: int, strides: tuple[int, ...] = YOLOX_STRIDES) -> tuple[np.ndarray, np.ndarray]:
    """Return `(grid, stride_per_row)`: cell offsets `(N, 2)` and the stride of each row, in YOLOX row order."""
    grids: list[np.ndarray] = []
    expanded: list[np.ndarray] = []
    for stride in strides:
        cells_h, cells_w = in_h // stride, in_w // stride
        xs, ys = np.meshgrid(np.arange(cells_w), np.arange(cells_h))
        grids.append(np.stack((xs, ys), axis=2).reshape(-1, 2))
        expanded.append(np.full((cells_h * cells_w, 1), stride))
    return np.concatenate(grids).astype(np.float32), np.concatenate(expanded).astype(np.float32)


def decode_yolox(outputs: list[np.ndarray], meta: PrepMeta, params: PredictParams, opts: DecodeOptions) -> Decoded:
    """`(1, N, 5+nc)` raw head output: add the grid, multiply by strides, exp(w, h); score = objectness x class."""
    data = squeeze_batch(outputs[0]).astype(np.float32, copy=False)
    grid, strides = yolox_grid(meta.in_h, meta.in_w)
    if grid.shape[0] != data.shape[0]:
        raise ValueError(
            f"yolox grid has {grid.shape[0]} cells for input {meta.in_w}x{meta.in_h}, model gave {data.shape[0]}"
        )
    centres = (data[:, :2] + grid) * strides
    sizes = np.exp(data[:, 2:4]) * strides
    boxes = cxcywh_to_xyxy(np.concatenate([centres, sizes], axis=1))
    class_probs = data[:, 5:] * data[:, 4:5]
    class_ids = class_probs.argmax(axis=1)
    scores = class_probs[np.arange(len(class_ids)), class_ids]
    return finish(boxes, scores, class_ids, meta, params, nms_needed=True)
