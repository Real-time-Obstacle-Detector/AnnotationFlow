"""Use cases of the compression routes: list algorithms, preview one algorithm or a whole chain."""

from __future__ import annotations

import time

import cv2
import numpy as np

from app.core.config import Settings
from app.core.errors import ApiError
from app.core.preprocess import PreviewStore, load_image, parse_params
from app.services.preprocess.compress.engine.pipeline import run_config
from app.services.preprocess.compress.engine.registry import ALGORITHMS, Algorithm
from app.services.preprocess.compress.engine.types import AlgorithmUnavailableError, CompressResult, Geometry
from app.services.preprocess.compress.schemas import (
    AlgoPreviewIn,
    AlgorithmOut,
    AlgorithmsOut,
    ChainPreviewIn,
    CompressPreviewOut,
    CompressStats,
    StepBytes,
)
from app.shared.cvimage import ImageReadError, decode, encode
from app.shared.metrics import psnr, round_or_none, ssim

BASELINE_EXT = ".jpg"
BASELINE_FLAGS = [cv2.IMWRITE_JPEG_QUALITY, 95]


def list_algorithms() -> AlgorithmsOut:
    """`GET /preprocess/compress/algorithms`: every algorithm, its schema and whether this build can run it."""
    items = []
    for algo in ALGORITHMS.values():
        available, reason = algo.availability()
        items.append(
            AlgorithmOut(
                id=algo.info.id,
                title=algo.info.title,
                group=algo.info.group,
                available=available,
                reason=reason,
                lossy=algo.lossy,
                cost=algo.info.cost,
                hint=algo.info.hint,
                params_schema=algo.info.schema(),
                doc=algo.info.doc,
            )
        )
    return AlgorithmsOut(items=items)


def require_algorithm(algo_id: str) -> Algorithm:
    """Return a registered algorithm.

    Raises:
        ApiError: `404 algorithm_not_found`.
    """
    algo = ALGORITHMS.get(algo_id)
    if algo is None:
        raise ApiError("algorithm_not_found", f"Unknown algorithm '{algo_id}'.", 404, {"available": list(ALGORITHMS)})
    return algo


def unavailable_error(error: AlgorithmUnavailableError, algo_id: str) -> ApiError:
    """Convert a codec-unavailable failure to `409 algorithm_unavailable`."""
    return ApiError("algorithm_unavailable", str(error), 409, {"algorithm": algo_id, "reason": error.reason})


def restore_size(
    after: np.ndarray, geometry: Geometry | None, original_shape: tuple[int, ...]
) -> tuple[np.ndarray, bool]:
    """Return `after` at the original size so PSNR/SSIM can compare it, and whether that is approximate.

    The letterbox padding is cropped away first; a changed size is scaled back with bilinear interpolation.
    """
    if geometry is None or after.shape == original_shape:
        return after, False
    content = after
    if geometry.kind == "letterbox":
        left, top = round(geometry.pad_x), round(geometry.pad_y)
        content = after[top : after.shape[0] - top, left : after.shape[1] - left]
    height, width = original_shape[:2]
    return np.asarray(cv2.resize(content, (width, height), interpolation=cv2.INTER_LINEAR)), True


def _stats(
    original: np.ndarray,
    bytes_before: int,
    final: np.ndarray,
    encoded: bytes,
    encoded_as: str,
    geometry: Geometry | None,
    encode_ms: float,
    steps: list[StepBytes],
) -> CompressStats:
    """Compute sizes and quality numbers.

    PSNR/SSIM compare the final pixels with the original (scaled back when the size changed, `psnr_approx`).
    """
    reference, approximate = restore_size(final, geometry, original.shape)
    return CompressStats(
        bytes_before=bytes_before,
        bytes_after=len(encoded),
        ratio=round(len(encoded) / bytes_before, 3) if bytes_before else 0.0,
        width_before=original.shape[1],
        height_before=original.shape[0],
        width_after=final.shape[1],
        height_after=final.shape[0],
        psnr_db=round_or_none(psnr(original, reference)),
        psnr_approx=approximate,
        ssim=round_or_none(ssim(original, reference), 3),
        encode_ms=round(encode_ms, 1),
        encoded_as=encoded_as,
        steps=steps,
    )


def preview_algorithm(settings: Settings, algo_id: str, request: AlgoPreviewIn) -> CompressPreviewOut:
    """`POST /preprocess/compress/algorithms/{algo}/preview`: run one algorithm on one full-size image.

    The output size is measured by really encoding: codec algorithms use their own bytes, the others are
    measured as JPEG quality 95.

    Raises:
        ApiError: `404 algorithm_not_found` / `image_not_found`, `409 algorithm_unavailable`, `422 params_invalid`.
    """
    algo = require_algorithm(algo_id)
    params = parse_params(algo.info.params, request.params)
    path, original = load_image(settings, request.image)
    started = time.perf_counter()
    try:
        result: CompressResult = algo.apply(original, params)
        encoded, ext = result.encoded, result.ext
        if encoded is None:
            encoded, ext = encode(result.image, BASELINE_EXT, BASELINE_FLAGS), BASELINE_EXT
    except AlgorithmUnavailableError as error:
        raise unavailable_error(error, algo_id) from error
    encode_ms = (time.perf_counter() - started) * 1000
    assert encoded is not None and ext is not None
    try:
        shown = decode(encoded) if result.encoded is not None else result.image
    except ImageReadError:  # an encoder this build writes but cannot read back (rare AVIF builds)
        shown = result.image
    links = PreviewStore(settings).save(original, shown)
    stats = _stats(original, path.stat().st_size, shown, encoded, ext.lstrip("."), result.geometry, encode_ms, [])
    return CompressPreviewOut(
        preview_id=links.preview_id, before_url=links.before_url, after_url=links.after_url, stats=stats
    )


def preview_chain(settings: Settings, request: ChainPreviewIn) -> CompressPreviewOut:
    """`POST /preprocess/compress/chain/preview`: the whole stage config on one image, with bytes after each step.

    Raises:
        ApiError: `404 image_not_found`, `409 algorithm_unavailable`.
    """
    path, original = load_image(settings, request.image)
    started = time.perf_counter()
    try:
        outcome = run_config(original, request.config, keep_steps=True)
    except AlgorithmUnavailableError as error:
        raise unavailable_error(error, request.config.format) from error
    encode_ms = (time.perf_counter() - started) * 1000
    steps = [
        StepBytes(
            step=name,
            bytes=len(encode(image, BASELINE_EXT, BASELINE_FLAGS)),
            width=image.shape[1],
            height=image.shape[0],
        )
        for name, image in outcome.steps
    ]
    steps.append(
        StepBytes(
            step=request.config.format,
            bytes=len(outcome.encoded),
            width=outcome.image.shape[1],
            height=outcome.image.shape[0],
        )
    )
    try:
        shown = decode(outcome.encoded)
    except ImageReadError:
        shown = outcome.image
    links = PreviewStore(settings).save(original, shown)
    stats = _stats(
        original,
        path.stat().st_size,
        shown,
        outcome.encoded,
        outcome.ext.lstrip("."),
        outcome.geometry,
        encode_ms,
        steps,
    )
    return CompressPreviewOut(
        preview_id=links.preview_id, before_url=links.before_url, after_url=links.after_url, stats=stats
    )
