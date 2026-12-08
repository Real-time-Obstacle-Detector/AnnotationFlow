"""Detect and blur on one image: the work shared by the stage, the preview and the detect route."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from app.services.preprocess.privacy.engine.blur import blur_regions
from app.services.preprocess.privacy.engine.runtime import DetectorSet
from app.services.preprocess.privacy.engine.types import Region
from app.services.preprocess.privacy.schemas import PrivacyConfig


@dataclass
class Processed:
    """Result of anonymising one image.

    Attributes:
        image: The image with faces and plates blurred (the input object when nothing was found).
        faces: Faces that were blurred.
        plates: Plates that were blurred.
        errors: `{target: message}` for detectors that raised.
        ms: Detection plus blur time.
    """

    image: np.ndarray
    faces: list[Region] = field(default_factory=list)
    plates: list[Region] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    ms: float = 0.0


def find_regions(
    image: np.ndarray, detectors: DetectorSet, targets: Sequence[str]
) -> tuple[list[Region], list[Region], dict[str, str]]:
    """Run the requested detectors; a detector that raises is reported in the error map, not raised."""
    faces: list[Region] = []
    plates: list[Region] = []
    errors: dict[str, str] = {}
    if "face" in targets and detectors.face is not None:
        try:
            faces = detectors.face.detect(image)
        except Exception as error:  # a model failure must not stop the batch
            errors["face"] = str(error)
    if "plate" in targets and detectors.plate is not None:
        try:
            plates = detectors.plate.detect(image)
        except Exception as error:
            errors["plate"] = str(error)
    return faces, plates, errors


def anonymise(image: np.ndarray, detectors: DetectorSet, config: PrivacyConfig) -> Processed:
    """Detect faces and plates and blur them."""
    started = time.perf_counter()
    faces, plates, errors = find_regions(image, detectors, config.targets)
    regions = [*faces, *plates]
    out = image
    if regions:
        out, _used = blur_regions(image, [region.box for region in regions], config.blur)
    return Processed(image=out, faces=faces, plates=plates, errors=errors, ms=(time.perf_counter() - started) * 1000)
