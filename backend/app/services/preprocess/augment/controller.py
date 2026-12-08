"""Use cases of the augmentation routes: list ops, preview one op on one image, plan the image count."""

from __future__ import annotations

import time

import numpy as np
from pydantic import ValidationError

from app.core.config import Settings
from app.core.errors import ApiError
from app.core.ports import imports_port
from app.core.preprocess import PreviewStore, load_image
from app.services.preprocess.augment.engine.registry import OPS, AugOp, copy_labels, sample_params
from app.services.preprocess.augment.engine.seeds import rng_for
from app.services.preprocess.augment.schemas import (
    AugmentOp,
    AugmentOpOut,
    AugmentOpsOut,
    AugmentPlanIn,
    AugmentPlanOut,
    AugmentPreviewIn,
    AugmentPreviewOut,
    AugmentPreviewStats,
)
from app.shared.cvimage import PREVIEW_PROCESS_MAX_SIDE, fit_max_side

UPRIGHT_HINT = (
    "Street-scene detectors were trained on upright images; labels for vertical flips and 90/270 degree rotations "
    "may be less accurate."
)


def list_ops() -> AugmentOpsOut:
    """`GET /preprocess/augment/ops`."""
    return AugmentOpsOut(
        items=[
            AugmentOpOut(
                id=op.info.id,
                title=op.info.title,
                group=op.info.group,
                variants=op.variants,
                hint=op.info.hint,
                variant_hints=op.hints,
                geometric=op.geometric,
                params_schema=op.info.schema(),
                doc=op.info.doc,
            )
            for op in OPS.values()
        ]
    )


def require_op(op_id: str) -> AugOp:
    """Return a registered op.

    Raises:
        ApiError: `404 op_not_found`.
    """
    op = OPS.get(op_id)
    if op is None:
        raise ApiError("op_not_found", f"Unknown augmentation op '{op_id}'.", 404, {"available": list(OPS)})
    return op


def preview_op(settings: Settings, op_id: str, request: AugmentPreviewIn) -> AugmentPreviewOut:
    """`POST /preprocess/augment/ops/{op}/preview`: make one augmented copy of one image.

    `random` ranges are sampled with `seed`, so the same request gives the same copy.

    Raises:
        ApiError: `404 op_not_found` / `image_not_found`, `422 params_invalid`.
    """
    op = require_op(op_id)
    entry = _validated(op_id, request)
    _path, image = load_image(settings, request.image)
    before = fit_max_side(image, PREVIEW_PROCESS_MAX_SIDE)
    rng = rng_for(request.seed, "preview", op_id)
    params = sample_params(op, entry.params, entry.random, rng)
    started = time.perf_counter()
    after: np.ndarray = op.apply(before, params, rng)
    ms = (time.perf_counter() - started) * 1000
    links = PreviewStore(settings).save(before, after)
    return AugmentPreviewOut(
        preview_id=links.preview_id,
        before_url=links.before_url,
        after_url=links.after_url,
        stats=AugmentPreviewStats(
            ms=round(ms, 1), sampled_params=params.model_dump(), width=after.shape[1], height=after.shape[0]
        ),
    )


def _validated(op_id: str, request: AugmentPreviewIn) -> AugmentOp:
    """Validate the preview body as an op entry, answering `422 params_invalid`."""
    try:
        return AugmentOp(op=op_id, params=request.params or {}, random=request.random)
    except ValidationError as error:
        fields = [
            {"field": ".".join(str(p) for p in e["loc"] if p != "__root__"), "message": e["msg"]}
            for e in error.errors()
        ]
        raise ApiError("params_invalid", "The parameters are not valid.", 422, {"fields": fields}) from error


def plan_counts(images_in: int, entries: list[AugmentOp]) -> AugmentPlanOut:
    """Count the images: every entry makes one full copy set, plus the originals."""
    labels = copy_labels([(entry.op, entry.params) for entry in entries])
    per_op = dict.fromkeys(labels, images_in)
    warnings = [
        f"Augmentation multiplies images by {1 + len(entries)}: {images_in} in, {images_in * (1 + len(entries))} out."
    ]
    if any(
        (entry.op == "flip" and entry.params.get("axis") == "vertical")
        or (entry.op == "rotate" and entry.params.get("angle", 90) in (90, 270))
        for entry in entries
    ):
        warnings.append(UPRIGHT_HINT)
    return AugmentPlanOut(
        images_in=images_in, images_out=images_in * (1 + len(entries)), per_op=per_op, warnings=warnings
    )


def plan(settings: Settings, request: AugmentPlanIn) -> AugmentPlanOut:
    """`POST /preprocess/augment/plan`: predicted image count for an import and an op list.

    Raises:
        ApiError: `404 import_not_found`.
    """
    info = imports_port().get(settings, request.import_id)
    if info is None:
        raise ApiError("import_not_found", f"Import '{request.import_id}' was not found.", 404)
    return plan_counts(info.file_count, request.ops)
