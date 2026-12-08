"""Registry of the augmentation ops and the helpers that turn an op entry into concrete parameters."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel

from app.core.preprocess import OpInfo
from app.services.preprocess.augment.engine import (
    brightness_contrast,
    flip,
    gamma,
    gaussian_blur,
    hsv_shift,
    median_blur,
    motion_blur,
    noise,
    rotate,
)
from app.shared.types import BBox


@dataclass(frozen=True)
class AugOp:
    """One registered op.

    Attributes:
        info: Description and parameter model.
        apply: `apply(image, params, rng)`.
        label: Name part of the copy (`flip-h`, `noise`, ...); also the variant id with `_` for `-`.
        variants: Choices shown by the UI (each is its own copy set), or `None`.
        hints: Per-variant machine-readable hints.
        geometric: Whether the op moves pixels, so existing boxes must be transformed.
        box: Box transform `(box, params, width, height)` for geometric ops.
    """

    info: OpInfo
    apply: Callable[[np.ndarray, Any, np.random.Generator], np.ndarray]
    label: Callable[[Any], str]
    variants: list[str | int] | None
    hints: dict[str, str]
    geometric: bool
    box: Callable[[BBox, Any, int, int], BBox] | None

    def transform_box(self, box: BBox, params: BaseModel, width: int, height: int) -> BBox:
        """Return the box after the op (unchanged for photometric ops)."""
        return self.box(box, params, width, height) if self.box is not None else box


OPS: dict[str, AugOp] = {
    module.INFO.id: AugOp(
        info=module.INFO,
        apply=module.apply,
        label=module.label,
        variants=getattr(module, "VARIANTS", None),
        hints=getattr(module, "HINTS", {}),
        geometric=getattr(module, "GEOMETRIC", False),
        box=getattr(module, "transform_box", None),
    )
    for module in (
        flip,
        rotate,
        noise,
        brightness_contrast,
        gamma,
        hsv_shift,
        gaussian_blur,
        motion_blur,
        median_blur,
    )
}


def sample_params(
    op: AugOp, fixed: dict[str, Any], random: dict[str, list[float]] | None, rng: np.random.Generator
) -> BaseModel:
    """Build the parameters of one copy: fixed values, with each `random` range sampled uniformly.

    Integer fields get integers; fields marked `step: 2` (odd kernels) get odd integers.

    Raises:
        ValueError: If a random key is unknown or not numeric, or the sampled values are invalid.
    """
    model = op.info.params
    values = dict(fixed)
    for key, bounds in (random or {}).items():
        field = model.model_fields.get(key)
        if field is None or field.annotation not in (int, float):
            raise ValueError(f"'{key}' cannot be randomised for op '{op.info.id}'")
        low, high = bounds
        if field.annotation is int:
            extra = field.json_schema_extra
            raw_step = extra.get("step") if isinstance(extra, dict) else None
            step = raw_step if isinstance(raw_step, int) else 1
            count = int((high - low) // step)
            values[key] = int(low) + int(step) * int(rng.integers(0, count + 1))
        else:
            values[key] = float(rng.uniform(low, high))
    return model.model_validate(values)


def copy_labels(entries: list[tuple[str, dict[str, Any]]]) -> list[str]:
    """Return the unique name part of each op entry (`flip-h`, `noise`, `noise-2`, ...).

    Two entries that would produce the same label (two noise levels, say) get a counter so
    their files never collide.
    """
    seen: dict[str, int] = {}
    labels: list[str] = []
    for op_id, fixed in entries:
        op = OPS[op_id]
        base = op.label(op.info.params.model_validate(fixed))
        seen[base] = seen.get(base, 0) + 1
        labels.append(base if seen[base] == 1 else f"{base}-{seen[base]}")
    return labels
