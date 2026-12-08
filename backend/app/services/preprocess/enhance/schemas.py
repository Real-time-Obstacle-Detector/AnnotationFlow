"""Pydantic models of the enhancement stage config and of its API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, ValidationError, model_validator

from app.core.preprocess import ImageRef
from app.services.preprocess.enhance.engine.registry import OPS


class EnhanceStep(BaseModel):
    """One op of the chain with its (validated and completed) parameters."""

    op: str
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> EnhanceStep:
        """Reject unknown ops and fill the parameter defaults."""
        entry = OPS.get(self.op)
        if entry is None:
            raise ValueError(f"unknown enhancement op '{self.op}'; use one of {', '.join(OPS)}")
        try:
            self.params = entry.parse(self.params).model_dump()
        except ValidationError as error:
            raise ValueError(
                "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors())
            ) from error
        return self


class AutoConfig(BaseModel):
    """Apply the chain only to dark images (mean L below the threshold)."""

    only_if_dark: bool = False
    dark_threshold: float = Field(default=70.0, ge=1.0, le=254.0)


class EnhanceConfig(BaseModel):
    """Config of the `enhance` stage: an ordered op list and the optional dark-only rule."""

    ops: list[EnhanceStep] = Field(min_length=1)
    auto: AutoConfig = Field(default_factory=AutoConfig)


class EnhanceOpOut(BaseModel):
    """One op in `GET /preprocess/enhance/ops`."""

    id: str
    title: str
    group: str
    cost: str
    params_schema: dict[str, Any]
    doc: str


class EnhanceOpsOut(BaseModel):
    """Response of `GET /preprocess/enhance/ops`."""

    items: list[EnhanceOpOut]


class OpPreviewIn(BaseModel):
    """Body of `POST /preprocess/enhance/ops/{op}/preview`."""

    image: ImageRef
    params: dict[str, Any] = Field(default_factory=dict)


class ChainPreviewIn(BaseModel):
    """Body of `POST /preprocess/enhance/chain/preview`."""

    image: ImageRef
    config: EnhanceConfig


class StepStats(BaseModel):
    """What one step of a chain did."""

    op: str
    ms: float
    mean_l: float


class EnhanceStats(BaseModel):
    """Numbers shown under the before/after slider (`contrast` is the std of L)."""

    mean_l_before: float
    mean_l_after: float
    contrast_before: float
    contrast_after: float
    psnr_db: float | None = None
    ssim: float | None = None
    ms: float
    skipped: bool = False
    steps: list[StepStats] = Field(default_factory=list)


class EnhancePreviewOut(BaseModel):
    """Response of the preview routes."""

    preview_id: str
    before_url: str
    after_url: str
    stats: EnhanceStats
