"""Detector factory: resolves a `model_ref` into a `Detector` for one job.

`roboflow:default` calls the Roboflow workflow and `custom:<id>` runs a registered model in
its runtime env. `catalog:<id>` arrives with the catalog (Phase 4).
"""

from __future__ import annotations

from typing import Any

from app.core.db import get_engine
from app.core.logging import register_secret
from app.pipeline.definition import ROBOFLOW_KEY
from app.pipeline.errors import StageFailure
from app.pipeline.stage import JobContext
from app.services.models.custom import resolver
from app.services.models.detect.remote import RemoteDetector
from app.services.models.sources.roboflow.client import RoboflowWorkflowClient
from app.services.models.sources.roboflow.config import RoboflowOverrides, RoboflowSourceConfig
from app.services.models.sources.roboflow.detector import RoboflowDetector
from app.shared.types import Detector


def build_detector(config: Any, ctx: JobContext) -> Detector:
    """Create the detector for a detect stage config.

    Raises:
        StageFailure: `model_not_ready`, `model_load_failed`, `roboflow_key_required` or `roboflow_key_missing`.
        ApiError: A custom model that is unknown, changed or misses its runtime (see `resolver.resolve`).
    """
    kind, _, _ref = str(config.model_ref).partition(":")
    if kind == "custom":
        model = resolver.resolve(ctx.settings, get_engine(ctx.settings), str(config.model_ref))
        runtime_log = ctx.stage_logger("detect", "#runtime")
        return RemoteDetector(ctx.settings, model, config.device, on_log=lambda line: runtime_log.info(line))
    if kind != "roboflow":
        raise StageFailure("model_not_ready", f"Model source '{kind}' is not available yet.")

    overrides = RoboflowOverrides.model_validate(config.roboflow or {})
    runtime_key = ctx.secrets.get(ROBOFLOW_KEY)
    if overrides.api_key == "runtime" and not runtime_key:
        raise StageFailure("roboflow_key_required", "The run-time Roboflow API key is gone; submit the job again.")
    source = RoboflowSourceConfig.resolve(ctx.settings, overrides, runtime_key, config.conf)
    key = source.api_key.get_secret_value()
    if not key:
        raise StageFailure("roboflow_key_missing", "ROBOFLOW_API_KEY is not configured")
    register_secret(key)

    log = ctx.stage_logger("detect", "#roboflow")
    client = RoboflowWorkflowClient(source.to_workflow_config())
    return RoboflowDetector(
        client,
        name=source.workflow_id or "roboflow",
        on_warning=lambda message, image: log.warning(message, image=image),
    )
