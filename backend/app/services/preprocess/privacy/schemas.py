"""Pydantic models of the privacy stage config and of its API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.core.preprocess import ImageRef
from app.services.preprocess.privacy.engine.blur import BlurParams
from app.services.preprocess.privacy.engine.face_yunet import FaceParams
from app.services.preprocess.privacy.engine.plate_lpd import PlateParams

Target = Literal["face", "plate"]


def both_targets() -> list[Target]:
    """Default target list: faces and plates."""
    return ["face", "plate"]


class PrivacyConfig(BaseModel):
    """Config of the `privacy` stage (docs: 08-privacy/README, "Stage config")."""

    targets: list[Target] = Field(default_factory=both_targets, min_length=1)
    face: FaceParams = Field(default_factory=FaceParams)
    plate: PlateParams = Field(default_factory=PlateParams)
    blur: BlurParams = Field(default_factory=BlurParams)
    save_masks: bool = Field(default=False, description="Write the blurred boxes to `logs/privacy_boxes.jsonl`.")


class TargetOut(BaseModel):
    """One detector in `GET /preprocess/privacy/targets`."""

    id: Target
    model: str
    title: str
    state: Literal["ready", "not_downloaded", "downloading", "corrupt", "error"]
    error: str | None = None
    license: str
    source_url: str
    download_url: str
    sha256: str | None = None
    defaults: dict[str, float | int | bool]


class TargetsOut(BaseModel):
    """Response of the targets route, with the limits note the UI shows."""

    items: list[TargetOut]
    note: str


class DownloadIn(BaseModel):
    """Body of `POST /preprocess/privacy/models/download`; `confirm` must be true."""

    targets: list[Target] = Field(default_factory=both_targets, min_length=1)
    confirm: bool = False


class DownloadOut(BaseModel):
    """Response of the download route (the work continues in the background)."""

    targets: list[Target]
    state: Literal["downloading"] = "downloading"


class BoxOut(BaseModel):
    """One detected region."""

    box: list[float]
    score: float
    quad: list[list[float]] | None = None


class DetectIn(BaseModel):
    """Body of `POST /preprocess/privacy/detect`."""

    image: ImageRef
    targets: list[Target] = Field(default_factory=both_targets, min_length=1)
    face: FaceParams = Field(default_factory=FaceParams)
    plate: PlateParams = Field(default_factory=PlateParams)


class DetectOut(BaseModel):
    """Boxes only, nothing blurred."""

    faces: list[BoxOut]
    plates: list[BoxOut]
    ms: float


class PreviewIn(BaseModel):
    """Body of `POST /preprocess/privacy/preview`."""

    image: ImageRef
    config: PrivacyConfig = Field(default_factory=PrivacyConfig)


class PreviewStats(BaseModel):
    """Numbers under the slider."""

    faces: int
    plates: int
    ms: float


class PrivacyPreviewOut(BaseModel):
    """Response of the preview route: before, after and an overlay with the boxes drawn."""

    preview_id: str
    before_url: str
    after_url: str
    overlay_url: str | None = None
    stats: PreviewStats
