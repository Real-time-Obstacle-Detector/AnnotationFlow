"""Use cases of the privacy routes: targets and model state, confirmed model download, detect and preview."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import cast

import cv2
import numpy as np

from app.core.config import Settings
from app.core.errors import ApiError
from app.core.preprocess import PreviewStore, load_image
from app.services.preprocess.privacy.engine import models
from app.services.preprocess.privacy.engine.face_yunet import FaceParams
from app.services.preprocess.privacy.engine.plate_lpd import PlateParams
from app.services.preprocess.privacy.engine.process import anonymise, find_regions
from app.services.preprocess.privacy.engine.runtime import DetectorSet, PrivacyModelMissingError, load_detectors
from app.services.preprocess.privacy.engine.types import Region
from app.services.preprocess.privacy.schemas import (
    BoxOut,
    DetectIn,
    DetectOut,
    DownloadIn,
    DownloadOut,
    PreviewIn,
    PreviewStats,
    PrivacyPreviewOut,
    TargetOut,
    TargetsOut,
)

LIMITS_NOTE = (
    "Blurring reduces but does not guarantee anonymity. Faces in profile, very small, occluded or in heavy blur may "
    "be missed. Review before publishing. LPD-YuNet was trained mainly on Chinese plates; check it on your own images."
)
FACE_COLOR = (80, 200, 40)
PLATE_COLOR = (20, 140, 240)


def list_targets(settings: Settings) -> TargetsOut:
    """`GET /preprocess/privacy/targets`: detectors, whether their weights are present, and licences."""
    defaults: dict[str, dict[str, float | int | bool]] = {
        "face": FaceParams().model_dump(),
        "plate": PlateParams().model_dump(),
    }
    items = []
    for target, spec in models.SPECS.items():
        state, error = models.model_state(settings, target)
        items.append(
            TargetOut(
                id=target,
                model=spec.model_id,
                title=spec.title,
                state=state,
                error=error,
                license=spec.license,
                source_url=spec.source_page,
                download_url=spec.url,
                sha256=models.recorded_sha256(settings, target),
                defaults=defaults[target],
            )
        )
    return TargetsOut(items=items, note=LIMITS_NOTE)


def start_download(settings: Settings, request: DownloadIn) -> DownloadOut:
    """Validate a download request.

    Raises:
        ApiError: `422 confirmation_required` unless `confirm` is true (details list each file, source and licence).
    """
    wanted = list(dict.fromkeys(request.targets))
    if not request.confirm:
        raise ApiError(
            "confirmation_required",
            "Downloading the privacy models needs your confirmation: send `confirm: true`.",
            422,
            {"files": [{"target": t, "url": models.SPECS[t].url, "license": models.SPECS[t].license} for t in wanted]},
        )
    return DownloadOut(targets=wanted)


def run_download(settings: Settings, targets: list[str]) -> None:
    """Background task: fetch each requested model (state is readable through `list_targets`)."""
    for target in targets:
        models.download(settings, cast(models.Target, target))


def _require_detectors(settings: Settings, targets: Sequence[str], face: FaceParams, plate: PlateParams) -> DetectorSet:
    """Load detectors or answer `409 privacy_model_missing` naming the target."""
    try:
        return load_detectors(settings, targets, face, plate)
    except PrivacyModelMissingError as error:
        raise ApiError(
            "privacy_model_missing", str(error), 409, {"target": error.target, "state": error.state}
        ) from error


def _box(region: Region) -> BoxOut:
    """Convert a region to its API shape."""
    return BoxOut(
        box=[round(v, 1) for v in region.box],
        score=round(region.score, 3),
        quad=[[round(x, 1), round(y, 1)] for x, y in region.quad] if region.quad else None,
    )


def detect(settings: Settings, request: DetectIn) -> DetectOut:
    """`POST /preprocess/privacy/detect`: boxes on one image, nothing blurred.

    Raises:
        ApiError: `404 image_not_found`, `409 privacy_model_missing`.
    """
    detectors = _require_detectors(settings, request.targets, request.face, request.plate)
    _path, image = load_image(settings, request.image)
    started = time.perf_counter()
    faces, plates, errors = find_regions(image, detectors, request.targets)
    if errors:
        target, message = next(iter(errors.items()))
        raise ApiError("detector_failed", message, 500, {"target": target})
    return DetectOut(
        faces=[_box(r) for r in faces],
        plates=[_box(r) for r in plates],
        ms=round((time.perf_counter() - started) * 1000, 1),
    )


def draw_overlay(image: np.ndarray, faces: list[Region], plates: list[Region]) -> np.ndarray:
    """Return a copy with the detected boxes drawn (nothing blurred), for checking what was found."""
    out = image.copy()
    thickness = max(2, round(max(image.shape[:2]) / 400))
    for regions, color in ((faces, FACE_COLOR), (plates, PLATE_COLOR)):
        for region in regions:
            box = region.box
            cv2.rectangle(out, (round(box.x1), round(box.y1)), (round(box.x2), round(box.y2)), color, thickness)
    return out


def preview(settings: Settings, request: PreviewIn) -> PrivacyPreviewOut:
    """`POST /preprocess/privacy/preview`: before, blurred after and an overlay with the boxes.

    Raises:
        ApiError: `404 image_not_found`, `409 privacy_model_missing`.
    """
    config = request.config
    detectors = _require_detectors(settings, config.targets, config.face, config.plate)
    _path, image = load_image(settings, request.image)
    result = anonymise(image, detectors, config)
    if result.errors:
        target, message = next(iter(result.errors.items()))
        raise ApiError("detector_failed", message, 500, {"target": target})
    overlay = draw_overlay(image, result.faces, result.plates)
    links = PreviewStore(settings).save(image, result.image, overlay)
    return PrivacyPreviewOut(
        preview_id=links.preview_id,
        before_url=links.before_url,
        after_url=links.after_url,
        overlay_url=links.overlay_url,
        stats=PreviewStats(faces=len(result.faces), plates=len(result.plates), ms=round(result.ms, 1)),
    )
