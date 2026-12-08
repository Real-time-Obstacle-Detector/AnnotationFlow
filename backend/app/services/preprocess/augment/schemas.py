"""Pydantic models of the augmentation stage config and of its API."""

from __future__ import annotations

from typing import Any, Self

import numpy as np
from pydantic import BaseModel, Field, ValidationError, model_validator

from app.core.preprocess import ImageRef
from app.services.preprocess.augment.engine.registry import OPS, sample_params


class AugmentOp(BaseModel):
    """One op entry: fixed `params`, optional `random` ranges (`{"sigma": [5, 15]}`) sampled per image."""

    op: str
    params: dict[str, Any] = Field(default_factory=dict)
    random: dict[str, list[float]] | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        """Reject unknown ops and invalid fixed values or ranges (both ends of each range must be valid)."""
        entry = OPS.get(self.op)
        if entry is None:
            raise ValueError(f"unknown augmentation op '{self.op}'; use one of {', '.join(OPS)}")
        try:
            entry.info.params.model_validate(self.params)
            for key, bounds in (self.random or {}).items():
                if len(bounds) != 2 or bounds[0] > bounds[1]:
                    raise ValueError(f"range of '{key}' must be [low, high] with low <= high")
                for edge in bounds:
                    sample_params(entry, self.params, {key: [edge, edge]}, np.random.default_rng(0))
        except ValidationError as error:
            raise ValueError(
                "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors())
            ) from error
        return self


class AugmentConfig(BaseModel):
    """Config of the `augment` stage: every entry is one full copy set (D31)."""

    seed: int = 42
    ops: list[AugmentOp] = Field(min_length=1)


class AugmentOpOut(BaseModel):
    """One op in `GET /preprocess/augment/ops`."""

    id: str
    title: str
    group: str
    variants: list[str | int] | None = None
    hint: str | None = None
    variant_hints: dict[str, str] = Field(default_factory=dict)
    geometric: bool
    params_schema: dict[str, Any]
    doc: str


class AugmentOpsOut(BaseModel):
    """Response of the listing."""

    items: list[AugmentOpOut]


class AugmentPreviewIn(BaseModel):
    """Body of `POST /preprocess/augment/ops/{op}/preview`."""

    image: ImageRef
    params: dict[str, Any] | None = None
    random: dict[str, list[float]] | None = None
    seed: int = 42


class AugmentPreviewStats(BaseModel):
    """What the preview did."""

    ms: float
    sampled_params: dict[str, Any]
    width: int
    height: int


class AugmentPreviewOut(BaseModel):
    """Response of the preview route."""

    preview_id: str
    before_url: str
    after_url: str
    stats: AugmentPreviewStats


class AugmentPlanIn(BaseModel):
    """Body of `POST /preprocess/augment/plan`."""

    import_id: str
    ops: list[AugmentOp] = Field(min_length=1)


class AugmentPlanOut(BaseModel):
    """How many images the augmentation makes (D28, D31)."""

    images_in: int
    images_out: int
    per_op: dict[str, int]
    warnings: list[str] = Field(default_factory=list)
