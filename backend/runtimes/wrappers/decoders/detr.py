"""Decoder of DETR-style detectors (DETR, RT-DETR, D-FINE ONNX exports)."""

from __future__ import annotations

import numpy as np

from runtimes.datatypes import Decoded, DecodeOptions, PredictParams, PrepMeta
from runtimes.wrappers.decoders.common import cxcywh_to_xyxy, finish, squeeze_batch


def _softmax(values: np.ndarray) -> np.ndarray:
    """Row-wise softmax."""
    shifted = values - values.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return np.asarray(exp / exp.sum(axis=-1, keepdims=True))


def _sigmoid(values: np.ndarray) -> np.ndarray:
    """Element-wise logistic function."""
    return np.asarray(1.0 / (1.0 + np.exp(-values)))


def _split_outputs(outputs: list[np.ndarray], names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Return `(logits, boxes)`: boxes are the tensor with a last dimension of four (or named `*boxes*`)."""
    by_name = {name: out for name, out in zip(names, outputs, strict=False)}
    box_key = next((n for n in by_name if "box" in n.lower()), None)
    logit_key = next((n for n in by_name if "logit" in n.lower() or "score" in n.lower()), None)
    if box_key and logit_key:
        return squeeze_batch(by_name[logit_key]), squeeze_batch(by_name[box_key])
    if len(outputs) < 2:
        raise ValueError("detr needs two outputs: logits and boxes")
    first, second = squeeze_batch(outputs[0]), squeeze_batch(outputs[1])
    if second.shape[-1] == 4 and first.shape[-1] != 4:
        return first, second
    if first.shape[-1] == 4 and second.shape[-1] != 4:
        return second, first
    raise ValueError("could not tell logits from boxes; the boxes tensor must end in 4")


def decode_detr(outputs: list[np.ndarray], meta: PrepMeta, params: PredictParams, opts: DecodeOptions) -> Decoded:
    """`logits (1, Q, nc[+1])` and `boxes (1, Q, 4)` as normalised cx,cy,w,h.

    Activation: `softmax` (original DETR: last logit is "no object" and is dropped) or `sigmoid`
    (RT-DETR, D-FINE). `auto` picks softmax when the logits have `num_classes + 1` columns.
    No NMS: the set prediction is already one box per query.
    """
    logits, boxes = _split_outputs(outputs, opts.output_names)
    logits = logits.astype(np.float32, copy=False)
    mode = opts.detr_activation
    if mode == "auto":
        mode = "softmax" if opts.num_classes and logits.shape[-1] == opts.num_classes + 1 else "sigmoid"
    if mode == "softmax":
        probs = _softmax(logits)[:, :-1]
        class_ids = probs.argmax(axis=1)
        scores = probs[np.arange(len(class_ids)), class_ids]
        query_ids = np.arange(len(class_ids))
    else:
        probs = _sigmoid(logits)
        flat = probs.reshape(-1)
        top = np.argsort(-flat, kind="stable")[: params.max_det]
        scores = flat[top]
        query_ids, class_ids = np.divmod(top, probs.shape[1])
    xyxy = cxcywh_to_xyxy(boxes.astype(np.float32, copy=False))[query_ids]
    xyxy[:, [0, 2]] *= meta.in_w
    xyxy[:, [1, 3]] *= meta.in_h
    return finish(xyxy, scores, class_ids.astype(np.int64), meta, params, nms_needed=False)
