"""Use cases of the enhancement routes: list ops and preview one op or a whole chain on one image."""

from __future__ import annotations

import time

import numpy as np

from app.core.config import Settings
from app.core.errors import ApiError
from app.core.preprocess import PreviewStore, load_image, parse_params
from app.services.preprocess.enhance.engine.registry import OPS, EnhanceOp
from app.services.preprocess.enhance.schemas import (
    ChainPreviewIn,
    EnhanceConfig,
    EnhanceOpOut,
    EnhanceOpsOut,
    EnhancePreviewOut,
    EnhanceStats,
    OpPreviewIn,
    StepStats,
)
from app.shared.cvimage import PREVIEW_PROCESS_MAX_SIDE, fit_max_side
from app.shared.metrics import contrast_l, mean_l, psnr, round_or_none, ssim


def list_ops() -> EnhanceOpsOut:
    """`GET /preprocess/enhance/ops`."""
    return EnhanceOpsOut(
        items=[
            EnhanceOpOut(
                id=op.info.id,
                title=op.info.title,
                group=op.info.group,
                cost=op.info.cost,
                params_schema=op.info.schema(),
                doc=op.info.doc,
            )
            for op in OPS.values()
        ]
    )


def require_op(op_id: str) -> EnhanceOp:
    """Return a registered op.

    Raises:
        ApiError: `404 op_not_found`.
    """
    entry = OPS.get(op_id)
    if entry is None:
        raise ApiError("op_not_found", f"Unknown enhancement op '{op_id}'.", 404, {"available": list(OPS)})
    return entry


def _stats(before: np.ndarray, after: np.ndarray, ms: float, steps: list[StepStats], skipped: bool) -> EnhanceStats:
    """Build the stats block shared by both preview kinds."""
    return EnhanceStats(
        mean_l_before=round(mean_l(before), 1),
        mean_l_after=round(mean_l(after), 1),
        contrast_before=round(contrast_l(before), 1),
        contrast_after=round(contrast_l(after), 1),
        psnr_db=round_or_none(psnr(before, after)),
        ssim=round_or_none(ssim(before, after), 3),
        ms=round(ms, 1),
        skipped=skipped,
        steps=steps,
    )


def preview_op(settings: Settings, op_id: str, request: OpPreviewIn) -> EnhancePreviewOut:
    """`POST /preprocess/enhance/ops/{op}/preview`: run one op on one image (at most 1600 px on the long side).

    Raises:
        ApiError: `404 op_not_found` / `image_not_found`, `422 params_invalid`.
    """
    entry = require_op(op_id)
    params = parse_params(entry.info.params, request.params)
    _path, image = load_image(settings, request.image)
    before = fit_max_side(image, PREVIEW_PROCESS_MAX_SIDE)
    started = time.perf_counter()
    after = entry.apply(before, params)
    ms = (time.perf_counter() - started) * 1000
    links = PreviewStore(settings).save(before, after)
    return EnhancePreviewOut(
        preview_id=links.preview_id,
        before_url=links.before_url,
        after_url=links.after_url,
        stats=_stats(before, after, ms, [StepStats(op=op_id, ms=round(ms, 1), mean_l=round(mean_l(after), 1))], False),
    )


def run_chain(image: np.ndarray, config: EnhanceConfig) -> tuple[np.ndarray, list[StepStats], bool]:
    """Apply a configured chain to one image, honouring `auto.only_if_dark`.

    Returns:
        `(image, per-step stats, skipped)`.
    """
    if config.auto.only_if_dark and mean_l(image) >= config.auto.dark_threshold:
        return image, [], True
    steps: list[StepStats] = []
    for step in config.ops:
        started = time.perf_counter()
        image = OPS[step.op].run(image, step.params)
        steps.append(
            StepStats(op=step.op, ms=round((time.perf_counter() - started) * 1000, 1), mean_l=round(mean_l(image), 1))
        )
    return image, steps, False


def preview_chain(settings: Settings, request: ChainPreviewIn) -> EnhancePreviewOut:
    """`POST /preprocess/enhance/chain/preview`: run the whole configured chain on one image."""
    _path, image = load_image(settings, request.image)
    before = fit_max_side(image, PREVIEW_PROCESS_MAX_SIDE)
    started = time.perf_counter()
    after, steps, skipped = run_chain(before, request.config)
    ms = (time.perf_counter() - started) * 1000
    links = PreviewStore(settings).save(before, after)
    return EnhancePreviewOut(
        preview_id=links.preview_id,
        before_url=links.before_url,
        after_url=links.after_url,
        stats=_stats(before, after, ms, steps, skipped),
    )
