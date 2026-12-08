"""`RefiningDetector`: any detector's boxes, tightened by SAM 2.1 in its own runtime host (LM-21, WR-21).

A refined box replaces the original only when they overlap enough, so SAM cannot jump to another object.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.pipeline.errors import StageFailure
from app.services.models.custom.resolver import ResolvedModel
from app.services.models.runtimes import hosts
from app.services.models.runtimes.host_client import HostCrashed, HostError
from app.shared.bbox import clip, iou
from app.shared.types import BBox, Detection, Detector, DetectorInfo, DetectParams

MIN_IOU = 0.5


def accept(old: Detection, new: list[float] | None, width: int, height: int) -> Detection:
    """The refined detection if the new box overlaps the old one by at least `MIN_IOU`, else the old one."""
    if new is None:
        return old
    box = clip(BBox(*new), width, height)
    if iou(old.box, box) < MIN_IOU:
        return old
    return old.model_copy(update={"x1": box.x1, "y1": box.y1, "x2": box.x2, "y2": box.y2})


class RefiningDetector:
    """Wraps a detector and refines its boxes.

    Raises:
        StageFailure: `model_load_failed` when SAM cannot be loaded.
    """

    def __init__(
        self,
        inner: Detector,
        settings: Settings,
        sam: ResolvedModel,
        device: str = "auto",
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        self.inner = inner
        self.sam = sam
        self._pool = hosts.get_pool(settings)
        try:
            self._entry = self._pool.acquire(settings, sam.runtime, sam.model_id, sam.payload, device, on_log)
        except HostError as error:
            inner.close()
            raise StageFailure("model_load_failed", f"'{sam.name}' could not be loaded: {error.message}") from error
        self._closed = False

    @property
    def last_raw(self) -> Any:
        """The inner detector's raw response, if it keeps one."""
        return getattr(self.inner, "last_raw", None)

    def info(self) -> DetectorInfo:
        """The inner detector's facts."""
        return self.inner.info()

    def predict(self, image_path: Path, params: DetectParams) -> list[Detection]:
        """Detect, then tighten each box."""
        found = self.inner.predict(image_path, params)
        if not found:
            return found
        from app.shared.imageio import image_size

        try:
            reply = self._entry.client.request(
                "refine", image_path=str(image_path.resolve()), boxes=[list(d.box) for d in found]
            )
        except HostCrashed as error:
            raise StageFailure("runtime_crashed", f"The {self.sam.runtime} runtime stopped: {error.message}") from error
        width, height = image_size(image_path)
        return [accept(det, box, width, height) for det, box in zip(found, reply["boxes"], strict=True)]

    def close(self) -> None:
        """Release both models."""
        self.inner.close()
        if not self._closed:
            self._closed = True
            self._pool.release(self._entry)
