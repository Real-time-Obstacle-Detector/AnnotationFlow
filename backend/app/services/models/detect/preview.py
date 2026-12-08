"""Run any model source on one image and draw the result (WR-15 and `POST /models/{id}/test`).

Used by the custom-model wizard's Test step. The overlay uses the same colours as the exported drawn-box images.
"""

from __future__ import annotations

import time
from pathlib import Path

from sqlalchemy import Engine

from app.core.config import Settings
from app.core.errors import ApiError
from app.core.logging import redact, register_secret
from app.core.preprocess import PreviewStore
from app.pipeline.errors import StageFailure
from app.services.models.detect import refs
from app.services.models.detect.refine import RefiningDetector
from app.services.models.detect.remote import RemoteDetector
from app.services.models.detect.schemas import DetectionOut, DetectOneOut, DetectOneParams, ImageSize, Timing
from app.services.models.runtimes.host_client import HostError
from app.services.models.sources.roboflow.client import RoboflowWorkflowClient
from app.services.models.sources.roboflow.config import RoboflowOverrides, RoboflowSourceConfig
from app.services.models.sources.roboflow.detector import RoboflowDetector
from app.shared.cvimage import ImageReadError, load_bgr
from app.shared.types import Detector, DetectParams
from app.shared.visualize import draw_detections


def _roboflow(settings: Settings, conf: float | None) -> Detector:
    """The Roboflow detector with the configured key (the image is uploaded, as in a job)."""
    source = RoboflowSourceConfig.resolve(settings, RoboflowOverrides(), None, conf)
    key = source.api_key.get_secret_value()
    if not key:
        raise ApiError("roboflow_key_missing", "ROBOFLOW_API_KEY is not configured", 400)
    register_secret(key)
    return RoboflowDetector(RoboflowWorkflowClient(source.to_workflow_config()), name=source.workflow_id or "roboflow")


def run_preview(
    settings: Settings, engine: Engine, model_ref: str, image_path: Path, params: DetectOneParams
) -> DetectOneOut:
    """Detect on one image and store the overlay.

    Raises:
        ApiError: `404 model_not_found`, `409 model_not_ready`, `409 runtime_missing`, `422 classes_unknown`,
            `422 image_unreadable`, `500 model_load_failed` or `500 predict_failed`.
    """
    try:
        image = load_bgr(image_path)
    except ImageReadError as error:
        raise ApiError("image_unreadable", str(error), 422) from error
    started = time.perf_counter()
    detector: Detector
    try:
        if model_ref.startswith("roboflow:"):
            detector = _roboflow(settings, params.conf)
        else:
            model = refs.resolve(settings, engine, model_ref, params.prompts, params.text_conf)
            unknown = sorted(set(params.classes or []) - set(model.spec.class_list))
            if unknown:
                raise ApiError("classes_unknown", "The model has no such classes.", 422, {"unknown": unknown})
            detector = RemoteDetector(settings, model, params.device)
        if params.refine:
            sam = refs.resolve_refiner(settings, engine, params.refine)
            detector = RefiningDetector(detector, settings, sam, params.device)
        loaded = time.perf_counter()
        try:
            found = detector.predict(
                image_path,
                DetectParams(conf=params.conf, iou=params.iou, classes=params.classes, device=params.device),
            )
            info = detector.info()
        finally:
            detector.close()
    except StageFailure as error:
        raise ApiError(error.code, error.message, 500) from error
    except HostError as error:
        raise ApiError("predict_failed", redact(error.message), 500) from error
    except ApiError:
        raise
    except Exception as error:  # a remote source can fail in many ways
        raise ApiError("predict_failed", redact(str(error)), 500) from error
    finished = time.perf_counter()
    links = PreviewStore(settings).save(image, image, draw_detections(image, found))
    return DetectOneOut(
        detections=[
            DetectionOut(class_name=d.class_name, class_id=d.class_id, score=d.score, box=[d.x1, d.y1, d.x2, d.y2])
            for d in found
        ],
        image=ImageSize(width=int(image.shape[1]), height=int(image.shape[0])),
        overlay_url=links.overlay_url or "",
        timing_ms=Timing(load=round((loaded - started) * 1000, 1), predict=round((finished - loaded) * 1000, 1)),
        device=info.device,
    )
