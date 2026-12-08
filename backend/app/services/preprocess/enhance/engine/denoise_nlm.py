"""Non-local means denoising for colour images (`cv2.fastNlMeansDenoisingColored`).

Each pixel becomes a weighted average of pixels whose surrounding patches look alike,
searched inside `search_window`, so texture and edges survive better than with a plain
blur. The image is converted to CIELAB; `h` filters lightness and `h_color` colour.
This is the slowest enhancement op. Docs: 07-quality-enhancement/algorithms/denoise-nlm.
"""

from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel, Field, field_validator

from app.core.preprocess import OpInfo


class Params(BaseModel):
    """Non-local means parameters."""

    h: float = Field(default=5.0, ge=1.0, le=20.0, description="Luminance strength; higher removes more detail.")
    h_color: float = Field(default=10.0, ge=1.0, le=20.0, description="Colour strength; 10 suits most images.")
    template_window: int = Field(default=7, ge=3, le=11, json_schema_extra={"step": 2}, description="Odd patch size.")
    search_window: int = Field(default=21, ge=7, le=35, json_schema_extra={"step": 2}, description="Odd search size.")

    @field_validator("template_window", "search_window")
    @classmethod
    def _odd(cls, value: int) -> int:
        """OpenCV requires odd window sizes."""
        if value % 2 == 0:
            raise ValueError("must be an odd number")
        return value


def apply(image: np.ndarray, params: Params) -> np.ndarray:
    """Denoise a BGR image."""
    return np.asarray(
        cv2.fastNlMeansDenoisingColored(
            image, None, params.h, params.h_color, params.template_window, params.search_window
        )
    )


INFO = OpInfo(
    "denoise_nlm",
    "Denoise (non-local means)",
    "denoise",
    Params,
    "07-quality-enhancement/algorithms/denoise-nlm",
    cost="high",
)
