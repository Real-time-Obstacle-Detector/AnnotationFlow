"""Registry of the compression algorithms: id to `OpInfo`, `apply` function and availability probe."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.core.preprocess import OpInfo
from app.services.preprocess.compress.engine import (
    avif,
    chroma_subsampling,
    color_quantization,
    jpeg,
    letterbox,
    png,
    resize,
    webp,
)
from app.services.preprocess.compress.engine.types import CompressResult


@dataclass(frozen=True)
class Algorithm:
    """One registered algorithm."""

    info: OpInfo
    apply: Callable[[np.ndarray, Any], CompressResult]
    lossy: bool
    availability: Callable[[], tuple[bool, str | None]]


def _always() -> tuple[bool, str | None]:
    """Algorithms that need no optional codec are always available."""
    return True, None


ALGORITHMS: dict[str, Algorithm] = {
    module.INFO.id: Algorithm(module.INFO, module.apply, module.LOSSY, getattr(module, "availability", _always))
    for module in (resize, letterbox, jpeg, webp, avif, png, chroma_subsampling, color_quantization)
}
