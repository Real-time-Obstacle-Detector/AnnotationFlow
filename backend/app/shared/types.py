"""Types shared by every layer: boxes, detections, detector contract and the pipeline `Item`.

`Detection` is the one shape every model source converts its native output into;
export formats are written only from it. Coordinates are pixels of the image that
was passed to the detector. See docs: 01-system-design/01-architecture section 3.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, NamedTuple, Protocol

from pydantic import BaseModel, ConfigDict, Field

ItemStatus = Literal["ok", "duplicate", "failed", "skipped"]


class BBox(NamedTuple):
    """Axis-aligned box in pixel corner format."""

    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    """One detected object in pixel `xyxy` coordinates."""

    model_config = ConfigDict(frozen=True)

    class_name: str
    class_id: int
    score: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def box(self) -> BBox:
        """The box as a `BBox`."""
        return BBox(self.x1, self.y1, self.x2, self.y2)


class DetectParams(BaseModel):
    """Per-call detection parameters (D26: confidence and NMS IoU, no tiling)."""

    conf: float | None = None
    iou: float | None = None
    classes: list[str] | None = None
    device: str = "auto"
    max_det: int | None = None


class DetectorInfo(BaseModel):
    """Static facts about a loaded detector."""

    name: str
    source: str
    classes: list[str] | None = None
    input_size: int | None = None
    runtime: str = "remote"
    device: str = "remote"


class Detector(Protocol):
    """Anything that turns one image into detections in pixel xyxy."""

    def info(self) -> DetectorInfo:
        """Return classes, input size, runtime and device."""
        ...

    def predict(self, image_path: Path, params: DetectParams) -> list[Detection]:
        """Run detection on one image file."""
        ...

    def close(self) -> None:
        """Release models, sockets or subprocesses."""
        ...


class Item(BaseModel):
    """One image in a job's working set (see docs: 01-system-design/02-stage-graph section 2)."""

    item_id: str
    source_id: str
    group_id: str | None = None
    variant: str = "original"
    name: str
    path: str
    status: ItemStatus = "ok"
    reason: str | None = None
    width: int | None = None
    height: int | None = None
    bytes: int | None = None
    sha256: str | None = None
    split: str | None = None
    detections: list[Detection] = Field(default_factory=list)
    history: list[dict[str, Any]] = Field(default_factory=list)
