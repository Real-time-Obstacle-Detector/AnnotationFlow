"""Pydantic models of the compression stage config and of its API."""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import BaseModel, Field, model_validator

from app.core.preprocess import ImageRef
from app.services.preprocess.compress.engine import avif as avif_algo
from app.services.preprocess.compress.engine import color_quantization as quantize_algo
from app.services.preprocess.compress.engine import jpeg as jpeg_algo
from app.services.preprocess.compress.engine import letterbox as letterbox_algo
from app.services.preprocess.compress.engine import png as png_algo
from app.services.preprocess.compress.engine import resize as resize_algo
from app.services.preprocess.compress.engine import webp as webp_algo

Format = Literal["jpg", "webp", "avif", "png"]


class CompressConfig(BaseModel):
    """Config of the `compress` stage.

    Order inside the stage: resize or letterbox, then quantise, then encode with `format`.
    `skip_if_larger` keeps the input file when nothing changed its size and the new
    encoding came out bigger (common for PNG of photos).
    """

    resize: resize_algo.Params | None = None
    letterbox: letterbox_algo.Params | None = None
    format: Format = "jpg"
    jpeg: jpeg_algo.Params = Field(default_factory=jpeg_algo.Params)
    webp: webp_algo.Params = Field(default_factory=webp_algo.Params)
    avif: avif_algo.Params = Field(default_factory=avif_algo.Params)
    png: png_algo.Params = Field(default_factory=png_algo.Params)
    quantize: quantize_algo.Params | None = None
    skip_if_larger: bool = True

    @model_validator(mode="after")
    def _one_geometry(self) -> Self:
        """Resize and letterbox both change the size; use only one."""
        if self.resize is not None and self.letterbox is not None:
            raise ValueError("use either resize or letterbox, not both")
        return self


class AlgorithmOut(BaseModel):
    """One algorithm in `GET /preprocess/compress/algorithms`."""

    id: str
    title: str
    group: str
    available: bool
    reason: str | None = None
    lossy: bool
    cost: str
    hint: str | None = None
    params_schema: dict[str, Any]
    doc: str


class AlgorithmsOut(BaseModel):
    """Response of the listing."""

    items: list[AlgorithmOut]


class AlgoPreviewIn(BaseModel):
    """Body of `POST /preprocess/compress/algorithms/{algo}/preview`."""

    image: ImageRef
    params: dict[str, Any] = Field(default_factory=dict)


class ChainPreviewIn(BaseModel):
    """Body of `POST /preprocess/compress/chain/preview`."""

    image: ImageRef
    config: CompressConfig


class StepBytes(BaseModel):
    """Size after one step of a chain (measured by encoding as JPEG q95 unless it is the codec step)."""

    step: str
    bytes: int
    width: int
    height: int


class CompressStats(BaseModel):
    """Numbers under the before/after slider."""

    bytes_before: int
    bytes_after: int
    ratio: float
    width_before: int
    height_before: int
    width_after: int
    height_after: int
    psnr_db: float | None = None
    psnr_approx: bool = False
    ssim: float | None = None
    encode_ms: float
    encoded_as: str
    steps: list[StepBytes] = Field(default_factory=list)


class CompressPreviewOut(BaseModel):
    """Response of the preview routes."""

    preview_id: str
    before_url: str
    after_url: str
    stats: CompressStats
