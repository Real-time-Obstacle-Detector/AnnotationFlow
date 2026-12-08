"""Output decoders for raw-tensor runners, selected by `spec.output.layout` (see docs: DECODERS.md)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from runtimes.datatypes import Decoded, DecodeOptions, PredictParams, PrepMeta
from runtimes.wrappers.decoders.detr import decode_detr
from runtimes.wrappers.decoders.ssd import decode_ssd
from runtimes.wrappers.decoders.yolo import decode_yolo_e2e, decode_yolo_v5, decode_yolo_v8, decode_yolox

Decoder = Callable[[list[np.ndarray], PrepMeta, PredictParams, DecodeOptions], Decoded]

DECODERS: dict[str, Decoder] = {
    "yolo_v8": decode_yolo_v8,
    "yolo_e2e": decode_yolo_e2e,
    "yolo_v5": decode_yolo_v5,
    "yolox": decode_yolox,
    "detr": decode_detr,
    "ssd": decode_ssd,
}


def get_decoder(layout: str) -> Decoder:
    """Return the decoder for a layout name.

    Raises:
        KeyError: If the layout is unknown.
    """
    if layout not in DECODERS:
        raise KeyError(f"unknown output layout '{layout}'; expected one of {sorted(DECODERS)}")
    return DECODERS[layout]
