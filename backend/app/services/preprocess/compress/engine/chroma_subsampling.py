"""Chroma subsampling: store colour (Cb, Cr) at a lower resolution than brightness (Y) inside a JPEG.

Human vision is less sensitive to colour detail than to luminance. 4:2:0 keeps full
resolution Y and halves chroma both ways (a quarter of the chroma samples), 4:2:2
halves it horizontally only and 4:4:4 keeps everything; fewer samples mean fewer DCT
blocks and a smaller file, at the cost of colour bleeding on strongly coloured edges.
Applies to JPEG only. Docs: 06-compression/algorithms/chroma-subsampling.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from app.core.preprocess import OpInfo
from app.services.preprocess.compress.engine import jpeg
from app.services.preprocess.compress.engine.types import CompressResult


class Params(BaseModel):
    """Chroma subsampling parameters."""

    sampling: jpeg.Sampling = "420"
    quality: int = Field(default=85, ge=0, le=100, description="JPEG quality used while comparing samplings.")


def apply(image: np.ndarray, params: Params) -> CompressResult:
    """Encode a JPEG with the chosen sampling factor."""
    return jpeg.apply(image, jpeg.Params(quality=params.quality, sampling=params.sampling))


INFO = OpInfo(
    "chroma_subsampling", "Chroma subsampling", "codec", Params, "06-compression/algorithms/chroma-subsampling"
)
LOSSY = True
