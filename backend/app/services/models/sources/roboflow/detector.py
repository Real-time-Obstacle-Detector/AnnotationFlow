"""`RoboflowDetector`: the Roboflow Workflow behind the `Detector` interface.

Roboflow answers with centre-x/y and width/height in pixels of the image it saw.
This class converts them to pixel `xyxy` in the coordinates of the file that was
sent, so every export format is written from the same `Detection` shape.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from app.services.models.sources.roboflow.parser import (
    compact_workflow_result,
    detections_from_result,
    first_result,
)
from app.shared.bbox import cxcywh_to_xyxy, scale
from app.shared.imageio import image_size
from app.shared.types import Detection, DetectorInfo, DetectParams


class ImageWorkflowClient(Protocol):
    """A client that can run one image through a workflow."""

    def run_image(self, image_path: Path) -> Any:
        """Run workflow inference for one image file."""
        ...


WarningCallback = Callable[[str, str], None]


class RoboflowDetector:
    """Detector backed by a Roboflow Workflow.

    Args:
        client: Workflow client (`RoboflowWorkflowClient` or a test fake).
        name: Display name, usually the workflow id.
        on_warning: Called with `(message, image_name)` for Roboflow upload warnings.

    Attributes:
        last_raw: Compacted raw response of the last call, for `detect/raw.jsonl`.
    """

    def __init__(
        self, client: ImageWorkflowClient, name: str = "roboflow", on_warning: WarningCallback | None = None
    ) -> None:
        self._client = client
        self._name = name
        self._on_warning = on_warning
        self._classes: list[str] = []
        self.last_raw: Any = None

    def info(self) -> DetectorInfo:
        """Return detector facts; classes are discovered lazily from responses."""
        return DetectorInfo(name=self._name, source="roboflow", classes=list(self._classes) or None)

    def predict(self, image_path: Path, params: DetectParams) -> list[Detection]:
        """Run the workflow on one image and convert the answer to `Detection` rows.

        The confidence is a workflow parameter fixed when the client is created,
        so `params.conf` is not applied again here.
        """
        raw = self._client.run_image(image_path)
        self.last_raw = compact_workflow_result(raw)
        result = first_result(raw)
        if result.get("upload_error_status") and self._on_warning is not None:
            self._on_warning(str(result.get("upload_message", "Roboflow upload warning")), image_path.name)

        meta, predictions = detections_from_result(result)
        actual_w, actual_h = image_size(image_path)
        reported_w, reported_h = meta["width"], meta["height"]
        if reported_w <= 0 or reported_h <= 0:
            reported_w, reported_h = actual_w, actual_h
        sx, sy = actual_w / reported_w, actual_h / reported_h

        detections: list[Detection] = []
        for prediction in predictions:
            name = str(prediction.get("class", prediction.get("class_id", "object")))
            if name not in self._classes:
                self._classes.append(name)
            raw_id = prediction.get("class_id")
            box = cxcywh_to_xyxy(
                float(prediction["x"]), float(prediction["y"]), float(prediction["width"]), float(prediction["height"])
            )
            if (sx, sy) != (1.0, 1.0):
                box = scale(box, sx, sy)
            detections.append(
                Detection(
                    class_name=name,
                    class_id=int(raw_id) if isinstance(raw_id, int) else self._classes.index(name),
                    score=float(prediction.get("confidence", 1.0)),
                    x1=box.x1,
                    y1=box.y1,
                    x2=box.x2,
                    y2=box.y2,
                )
            )
        return detections

    def close(self) -> None:
        """Nothing to release: the SDK client is stateless HTTP."""
