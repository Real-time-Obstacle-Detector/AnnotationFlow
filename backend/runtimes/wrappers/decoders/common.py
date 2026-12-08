"""Steps shared by the decoders: box format conversion, undoing preprocessing, thresholding."""

from __future__ import annotations

import numpy as np

from runtimes.datatypes import Decoded, DecodeOptions, PredictParams, PrepMeta
from runtimes.wrappers.decoders.nms import class_wise_nms


def cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert `(n, 4)` centre/size boxes to corner boxes."""
    out = np.empty_like(boxes)
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return out


def to_input_pixels(boxes: np.ndarray, meta: PrepMeta, opts: DecodeOptions) -> np.ndarray:
    """Scale normalised (0..1) boxes to model-input pixels; pixel boxes pass through."""
    if not opts.normalized:
        return boxes
    out = boxes.copy()
    out[:, [0, 2]] *= meta.in_w
    out[:, [1, 3]] *= meta.in_h
    return out


def undo_preprocess(boxes: np.ndarray, meta: PrepMeta) -> np.ndarray:
    """Map model-input pixel boxes back to the original image and clip them to it."""
    out = boxes.astype(np.float32).copy()
    out[:, [0, 2]] = (out[:, [0, 2]] - meta.pad_x) / meta.scale_x
    out[:, [1, 3]] = (out[:, [1, 3]] - meta.pad_y) / meta.scale_y
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, meta.orig_w)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, meta.orig_h)
    return out


def squeeze_batch(tensor: np.ndarray) -> np.ndarray:
    """Drop a leading batch dimension of size one."""
    return tensor[0] if tensor.ndim >= 3 and tensor.shape[0] == 1 else tensor


def finish(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    meta: PrepMeta,
    params: PredictParams,
    nms_needed: bool,
) -> Decoded:
    """Threshold, filter classes, run class-wise NMS (when needed), undo preprocessing and cap the count.

    `boxes` must already be xyxy in model-input pixels.
    """
    keep = scores >= params.conf
    if params.class_ids is not None:
        keep &= np.isin(class_ids, np.asarray(params.class_ids))
    boxes, scores, class_ids = boxes[keep], scores[keep], class_ids[keep]
    if nms_needed and len(scores):
        idx = class_wise_nms(boxes, scores, class_ids, params.iou, params.max_det)
    else:
        idx = np.argsort(-scores, kind="stable")[: params.max_det]
    boxes, scores, class_ids = boxes[idx], scores[idx], class_ids[idx]
    return Decoded(undo_preprocess(boxes, meta), scores.astype(np.float32), class_ids.astype(np.int64))
