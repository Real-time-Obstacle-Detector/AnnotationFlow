"""RoboflowDetector: cxcywh to xyxy conversion, round trip to YOLO rows and warnings."""

from pathlib import Path

import pytest

from app.services.exports.engine.yolo import detection_to_yolo_row, prediction_to_yolo_row
from app.services.models.sources.roboflow.detector import RoboflowDetector
from app.shared.bbox import cxcywh_to_xyxy, xyxy_to_cxcywh
from app.shared.types import DetectParams
from tests.support import FakeClient, bus_result, make_images


def test_predict_converts_centre_boxes_to_xyxy(tmp_path: Path) -> None:
    """Centre/size pixels become corner pixels and class names are kept."""
    image = make_images(tmp_path, ["bus.png"])[0]
    detector = RoboflowDetector(FakeClient(bus_result()))
    (detection,) = detector.predict(image, DetectParams())
    assert (detection.x1, detection.y1, detection.x2, detection.y2) == (40.0, 20.0, 60.0, 30.0)
    assert detection.class_name == "bus"
    assert detector.info().classes == ["bus"]


@pytest.mark.parametrize("box", [(50, 25, 20, 10), (33.3, 7.7, 12.5, 4.1), (0.5, 0.5, 1, 1)])
def test_round_trip_drift_is_below_1e6(box: tuple[float, float, float, float]) -> None:
    """cxcywh -> xyxy -> cxcywh keeps every value within 1e-6."""
    back = xyxy_to_cxcywh(cxcywh_to_xyxy(*box))
    assert all(abs(a - b) < 1e-6 for a, b in zip(box, back, strict=True))


def test_yolo_row_equals_v01_writer_output(tmp_path: Path) -> None:
    """Detection -> YOLO row equals the v0.1 `prediction_to_yolo_row` for in-bounds boxes."""
    image = make_images(tmp_path, ["bus.png"])[0]
    (detection,) = RoboflowDetector(FakeClient(bus_result())).predict(image, DetectParams())
    v01 = prediction_to_yolo_row({"class_id": 0, "x": 50, "y": 25, "width": 20, "height": 10}, 100, 50)
    assert detection_to_yolo_row(detection.model_copy(update={"class_id": 0}), 100, 50) == v01


def test_upload_warning_is_forwarded(tmp_path: Path) -> None:
    """A Roboflow upload error is reported through the warning callback with the image name."""
    response = bus_result()
    response[0]["upload_error_status"] = True
    response[0]["upload_message"] = "quota reached"
    seen: list[tuple[str, str]] = []
    detector = RoboflowDetector(FakeClient(response), on_warning=lambda message, image: seen.append((message, image)))
    detector.predict(make_images(tmp_path, ["bus.png"])[0], DetectParams())
    assert seen == [("quota reached", "bus.png")]
