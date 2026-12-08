"""Registry of the enhancement ops: id to `OpInfo` and `apply` function, in the suggested chain order."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel

from app.core.preprocess import OpInfo
from app.services.preprocess.enhance.engine import (
    bilateral,
    clahe,
    denoise_nlm,
    detail_enhance,
    gamma,
    unsharp,
    white_balance,
)


@dataclass(frozen=True)
class EnhanceOp:
    """One registered op: its description and its pure `apply(image, params)` function."""

    info: OpInfo
    apply: Callable[[np.ndarray, Any], np.ndarray]

    def parse(self, raw: dict[str, Any] | None) -> BaseModel:
        """Validate raw parameters against the op's model."""
        return self.info.params.model_validate(raw or {})

    def run(self, image: np.ndarray, raw: dict[str, Any] | None) -> np.ndarray:
        """Validate parameters and apply the op."""
        return self.apply(image, self.parse(raw))


OPS: dict[str, EnhanceOp] = {
    module.INFO.id: EnhanceOp(module.INFO, module.apply)
    for module in (white_balance, gamma, clahe, denoise_nlm, bilateral, unsharp, detail_enhance)
}
