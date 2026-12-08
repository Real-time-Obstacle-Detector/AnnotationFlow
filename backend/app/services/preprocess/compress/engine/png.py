"""Lossless PNG encoding where only the effort changes, never the pixels.

Each row is filtered (None, Sub, Up, Average, Paeth predictors) to make values more
compressible and the stream is then DEFLATE-compressed (LZ77 plus Huffman). A higher
`level` searches more for matches: smaller file, slower. Photos usually get bigger than
their JPEG source, which `skip_if_larger` guards against. Docs: 06-compression/algorithms/png.
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.core.preprocess import OpInfo
from app.services.preprocess.compress.engine.types import CompressResult
from app.shared.cvimage import encode

EXT = ".png"
STRATEGIES = {
    "default": "IMWRITE_PNG_STRATEGY_DEFAULT",
    "filtered": "IMWRITE_PNG_STRATEGY_FILTERED",
    "huffman_only": "IMWRITE_PNG_STRATEGY_HUFFMAN_ONLY",
    "rle": "IMWRITE_PNG_STRATEGY_RLE",
    "fixed": "IMWRITE_PNG_STRATEGY_FIXED",
}


class Params(BaseModel):
    """PNG parameters."""

    level: int = Field(default=6, ge=0, le=9, description="Compression level; higher is smaller and slower.")
    strategy: Literal["default", "filtered", "huffman_only", "rle", "fixed"] = "default"


def flags(params: Params) -> list[int]:
    """Return the `imwrite` flag list."""
    return [
        cv2.IMWRITE_PNG_COMPRESSION,
        params.level,
        cv2.IMWRITE_PNG_STRATEGY,
        int(getattr(cv2, STRATEGIES[params.strategy])),
    ]


def encode_image(image: np.ndarray, params: Params) -> bytes:
    """Encode to PNG bytes."""
    return encode(image, EXT, flags(params))


def apply(image: np.ndarray, params: Params) -> CompressResult:
    """Encode the image as PNG."""
    return CompressResult(image=image, encoded=encode_image(image, params), ext=EXT)


INFO = OpInfo("png", "PNG", "codec", Params, "06-compression/algorithms/png", cost="medium")
LOSSY = False
