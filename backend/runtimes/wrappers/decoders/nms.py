"""Greedy NMS on numpy: plain, and class-wise through the box-offset trick (D26, DECODERS.md)."""

from __future__ import annotations

import numpy as np


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU of one xyxy box against many; returns an array of `len(boxes)` values."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = np.clip(box[2] - box[0], 0, None) * np.clip(box[3] - box[1], 0, None)
    areas = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    union = area + areas - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy non-maximum suppression.

    Args:
        boxes: `(n, 4)` xyxy.
        scores: `(n,)`.
        iou_threshold: Boxes whose IoU with a kept box is above this are dropped.

    Returns:
        Indices of kept boxes, highest score first.
    """
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while order.size:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        overlap = box_iou(boxes[current], boxes[rest])
        order = rest[overlap <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def class_wise_nms(
    boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, iou_threshold: float, max_det: int = 300
) -> np.ndarray:
    """NMS applied per class by offsetting every class into its own coordinate range.

    Returns:
        Indices of kept boxes, highest score first, at most `max_det`.
    """
    if boxes.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64)
    span = float(boxes.max()) + 1.0
    shifted = boxes + class_ids.astype(boxes.dtype)[:, None] * span
    return nms(shifted, scores, iou_threshold)[:max_det]
