"""`RemoteDetector`: the `Detector` of a local model, backed by a pooled runtime host (WR-03, WR-14).

The core process never imports a framework. It sends image paths to the host and applies the shared
post-processing (D26) to what comes back.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from app.core.config import Settings
from app.pipeline.errors import StageFailure
from app.services.models.custom.resolver import ResolvedModel
from app.services.models.runtimes import hosts
from app.services.models.runtimes.host_client import HostCrashed, HostError
from app.shared.postprocess import RawDetection, finalize
from app.shared.types import Detection, DetectorInfo, DetectParams


class RemoteDetector:
    """Runs one custom model in its runtime env.

    Args:
        settings: Application settings.
        model: The checked model.
        device: Requested device (`auto` follows the order of the runtime).
        on_log: Receives the host's stderr lines and fallback notices.

    Raises:
        StageFailure: `model_load_failed` when the host cannot start or load the model.
    """

    def __init__(
        self,
        settings: Settings,
        model: ResolvedModel,
        device: str = "auto",
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        self.model = model
        self._pool = hosts.get_pool(settings)
        try:
            self._entry = self._pool.acquire(settings, model.runtime, model.model_id, model.payload, device, on_log)
        except HostError as error:
            raise StageFailure("model_load_failed", f"'{model.name}' could not be loaded: {error.message}") from error
        self._closed = False

    def info(self) -> DetectorInfo:
        """Classes, input size, runtime and the device actually used."""
        loaded = self._entry.load_info
        size = loaded.get("input_size") or [0]
        return DetectorInfo(
            name=self.model.name,
            source="custom",
            classes=list(loaded.get("classes") or self.model.spec.class_list),
            input_size=int(size[0]) or None,
            runtime=self.model.runtime,
            device=str(loaded.get("device", "cpu")),
        )

    def predict(self, image_path: Path, params: DetectParams) -> list[Detection]:
        """Detect on one image.

        Raises:
            StageFailure: `runtime_crashed` when the host died and its one restart is used up.
            HostError: The host could not process this image.
        """
        defaults = self.model.spec.defaults
        conf = defaults.conf if params.conf is None else params.conf
        request = {
            "conf": conf,
            "iou": defaults.iou if params.iou is None else params.iou,
            "max_det": defaults.max_det if params.max_det is None else params.max_det,
            "classes": params.classes,
        }
        try:
            reply = self._entry.client.predict(str(image_path.resolve()), request)
        except HostCrashed as error:
            raise StageFailure(
                "runtime_crashed", f"The {self.model.runtime} runtime stopped: {error.message}"
            ) from error
        raw = []
        for row in reply["detections"]:
            x1, y1, x2, y2 = (float(value) for value in row["box"])
            raw.append(RawDetection(x1, y1, x2, y2, float(row["score"]), int(row["cls"]), str(row["name"])))
        return finalize(raw, int(reply["width"]), int(reply["height"]), conf=conf, classes=params.classes)

    def close(self) -> None:
        """Give the host back to the pool; it stays loaded until it has been idle for the timeout."""
        if not self._closed:
            self._closed = True
            self._pool.release(self._entry)
