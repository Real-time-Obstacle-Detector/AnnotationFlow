"""Use cases of the Roboflow source: show the effective config and test credentials.

The test runs the workflow on one tiny generated image and maps SDK failures to
the documented error codes. The key is never logged or echoed.
"""

from __future__ import annotations

import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from PIL import Image

from app.core.config import Settings
from app.core.errors import ApiError
from app.core.logging import register_secret
from app.services.models.sources.roboflow.client import RoboflowWorkflowClient
from app.services.models.sources.roboflow.config import RoboflowOverrides, RoboflowSourceConfig
from app.services.models.sources.roboflow.detector import ImageWorkflowClient, RoboflowDetector
from app.services.models.sources.roboflow.schemas import RoboflowConfigOut, RoboflowTestIn, RoboflowTestOut
from app.shared.types import DetectParams

ClientFactory = Callable[[RoboflowSourceConfig], ImageWorkflowClient]


def effective_config(settings: Settings) -> RoboflowConfigOut:
    """Return `.env` defaults without the key."""
    return RoboflowConfigOut(
        api_url=settings.roboflow_api_url,
        api_key_set=bool(settings.roboflow_api_key),
        workspace_name=settings.roboflow_workspace_name,
        workflow_id=settings.roboflow_workflow_id,
        use_cache=settings.roboflow_use_cache,
        confidence=settings.roboflow_confidence,
    )


def map_error(error: Exception) -> ApiError:
    """Translate an SDK or network exception into an `ApiError` (401, 404 or 502)."""
    status = getattr(error, "status_code", None)
    if status in (401, 403):
        return ApiError("roboflow_unauthorized", "Roboflow rejected the API key.", 401)
    if status == 404:
        return ApiError("roboflow_workflow_not_found", "Roboflow could not find that workspace or workflow.", 404)
    return ApiError("roboflow_unreachable", "Roboflow could not be reached.", 502, {"error_type": type(error).__name__})


def _default_client(config: RoboflowSourceConfig) -> ImageWorkflowClient:
    """Build the real workflow client."""
    return RoboflowWorkflowClient(config.to_workflow_config())


def check_connection(
    settings: Settings, body: RoboflowTestIn, client_factory: ClientFactory | None = None
) -> RoboflowTestOut:
    """Run the workflow once on a 64 x 64 probe image.

    Raises:
        ApiError: `400 roboflow_key_missing`, `401 roboflow_unauthorized`,
            `404 roboflow_workflow_not_found`, `502 roboflow_unreachable`.
    """
    overrides = RoboflowOverrides(
        workspace_name=body.workspace_name, workflow_id=body.workflow_id, use_cache=body.use_cache
    )
    config = RoboflowSourceConfig.resolve(settings, overrides, runtime_key=body.api_key)
    if not config.api_key.get_secret_value():
        raise ApiError("roboflow_key_missing", "No Roboflow API key is configured.", 400)
    register_secret(config.api_key.get_secret_value())

    detector = RoboflowDetector((client_factory or _default_client)(config), name=config.workflow_id)
    with tempfile.TemporaryDirectory() as folder:
        probe = Path(folder) / "probe.jpg"
        Image.new("RGB", (64, 64), (128, 128, 128)).save(probe, "JPEG")
        started = time.monotonic()
        try:
            detections = detector.predict(probe, DetectParams())
        except Exception as error:
            raise map_error(error) from error
        latency = int((time.monotonic() - started) * 1000)
    return RoboflowTestOut(ok=True, latency_ms=latency, classes_seen=sorted({d.class_name for d in detections}))
