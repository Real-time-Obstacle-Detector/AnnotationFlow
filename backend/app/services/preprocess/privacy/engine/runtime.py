"""Builds the face and plate detectors from the downloaded weights.

`set_loader()` swaps in a fake loader so tests (and callers that already hold detectors)
never need the real weights.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import cast

from app.core.config import Settings
from app.services.preprocess.privacy.engine import models
from app.services.preprocess.privacy.engine.face_yunet import FaceParams, YuNetFaceDetector
from app.services.preprocess.privacy.engine.models import Target
from app.services.preprocess.privacy.engine.plate_lpd import LpdPlateDetector, PlateParams
from app.services.preprocess.privacy.engine.types import RegionDetector


class PrivacyModelMissingError(RuntimeError):
    """A needed model file is not downloaded (or is corrupt)."""

    def __init__(self, target: str, state: str) -> None:
        super().__init__(f"The {target} detector model is {state.replace('_', ' ')}.")
        self.target = target
        self.state = state


@dataclass
class DetectorSet:
    """The detectors a run needs; a target that was not requested is `None`."""

    face: RegionDetector | None = None
    plate: RegionDetector | None = None


Loader = Callable[[Settings, Sequence[str], FaceParams, PlateParams], DetectorSet]
_loader: Loader | None = None


def set_loader(loader: Loader | None) -> None:
    """Install (or remove with `None`) a replacement loader."""
    global _loader
    _loader = loader


def loader_overridden() -> bool:
    """Return whether a replacement loader is installed (models then count as available)."""
    return _loader is not None


def missing_targets(settings: Settings, targets: Sequence[str]) -> list[tuple[str, str]]:
    """Return `(target, state)` for every requested target whose model is not ready."""
    if _loader is not None:
        return []
    problems: list[tuple[str, str]] = []
    for target in targets:
        state, _error = models.model_state(settings, cast(Target, target))
        if state != "ready":
            problems.append((target, state))
    return problems


def load_detectors(settings: Settings, targets: Sequence[str], face: FaceParams, plate: PlateParams) -> DetectorSet:
    """Create the detectors for `targets`.

    Raises:
        PrivacyModelMissingError: If a requested model is not downloaded or is corrupt.
    """
    if _loader is not None:
        return _loader(settings, targets, face, plate)
    problems = missing_targets(settings, targets)
    if problems:
        raise PrivacyModelMissingError(*problems[0])
    result = DetectorSet()
    if "face" in targets:
        result.face = YuNetFaceDetector(models.model_path(settings, "face"), face)
    if "plate" in targets:
        result.plate = LpdPlateDetector(models.model_path(settings, "plate"), plate)
    return result
