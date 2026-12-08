"""Detector factory: resolves a `model_ref` into a `Detector` for one job.

`roboflow:default` calls the Roboflow workflow; `custom:<id>` and `catalog:<id>` run a
registered or downloaded model in its runtime env.
"""

from __future__ import annotations

from typing import Any

from app.core.db import get_engine
from app.core.logging import register_secret
from app.pipeline.definition import ROBOFLOW_KEY
from app.pipeline.errors import StageFailure
from app.pipeline.stage import JobContext
from app.services.models.detect import refs
from app.services.models.detect.refine import RefiningDetector
from app.services.models.detect.remote import RemoteDetector
from app.services.models.sources.roboflow.client import RoboflowWorkflowClient
from app.services.models.sources.roboflow.config import RoboflowOverrides, RoboflowSourceConfig
from app.services.models.sources.roboflow.detector import RoboflowDetector
from app.shared.types import Detector


def build_detector(config: Any, ctx: JobContext) -> Detector:
    """The detector of a detect stage, with SAM box refinement around it when `config.refine` names a model."""
    detector = _base_detector(config, ctx)
    if not config.refine:
        return detector
    sam = refs.resolve_refiner(ctx.settings, get_engine(ctx.settings), config.refine)
    log = ctx.stage_logger("detect", "#runtime")
    return RefiningDetector(detector, ctx.settings, sam, config.device, on_log=lambda line: log.info(line))


def _base_detector(config: Any, ctx: JobContext) -> Detector:
    """Create the detector for a detect stage config.

    Raises:
        StageFailure: `model_not_ready`, `model_load_failed`, `roboflow_key_required` or `roboflow_key_missing`.
        ApiError: A custom model that is unknown, changed or misses its runtime (see `resolver.resolve`).
    """
    kind, _, _ref = str(config.model_ref).partition(":")
    if kind in ("custom", "catalog"):
        model = refs.resolve(
            ctx.settings, get_engine(ctx.settings), str(config.model_ref), config.prompts, config.text_conf
        )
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
