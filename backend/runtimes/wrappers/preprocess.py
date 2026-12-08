"""Image preprocessing for tensor runners: letterbox or stretch, colour order, scaling, layout and dtype."""

from __future__ import annotations

import cv2
import numpy as np

from runtimes.datatypes import PrepMeta
from runtimes.spec import InputConfig

NUMPY_DTYPES = {"float32": np.float32, "float16": np.float16, "uint8": np.uint8, "int8": np.int8}


def letterbox(image: np.ndarray, in_h: int, in_w: int, pad_value: int) -> tuple[np.ndarray, PrepMeta]:
    """Resize keeping the aspect ratio and pad to `(in_h, in_w)` (the Ultralytics rounding rules)."""
    height, width = image.shape[:2]
    ratio = min(in_h / height, in_w / width)
    new_w, new_h = round(width * ratio), round(height * ratio)
    resized = (
        cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if (new_w, new_h) != (width, height)
        else image
    )
    pad_w, pad_h = (in_w - new_w) / 2, (in_h - new_h) / 2
    left, top = round(pad_w - 0.1), round(pad_h - 0.1)
    right, bottom = in_w - new_w - left, in_h - new_h - top
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(pad_value, pad_value, pad_value)
    )
    return padded, PrepMeta(width, height, in_w, in_h, ratio, ratio, float(left), float(top))


def prepare(image_bgr: np.ndarray, cfg: InputConfig) -> tuple[np.ndarray, PrepMeta]:
    """Turn a BGR uint8 image into a batch of one in the model's layout.

    Returns:
        The batch tensor and the metadata needed to map boxes back to the original image.
    """
    in_h, in_w = cfg.size
    height, width = image_bgr.shape[:2]
    if cfg.resize == "letterbox":
        image, meta = letterbox(image_bgr, in_h, in_w, cfg.pad_value)
    elif cfg.resize == "stretch":
        image = cv2.resize(image_bgr, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        meta = PrepMeta(width, height, in_w, in_h, in_w / width, in_h / height)
    else:
        image = image_bgr
        meta = PrepMeta(width, height, width, height)
    if cfg.color == "rgb":
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor: np.ndarray
    if cfg.dtype in ("uint8", "int8"):
        tensor = image.astype(np.int16) - (128 if cfg.dtype == "int8" else 0)
    else:
        tensor = (image.astype(np.float32) * cfg.scale - np.asarray(cfg.mean, dtype=np.float32)) / np.asarray(
            cfg.std, dtype=np.float32
        )
    if cfg.layout == "nchw":
        tensor = tensor.transpose(2, 0, 1)
    return np.ascontiguousarray(tensor[None]).astype(NUMPY_DTYPES[cfg.dtype], copy=False), meta
