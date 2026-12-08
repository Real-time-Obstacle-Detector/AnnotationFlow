"""`detect` stage: runs a `Detector` over every image and stores detections on the items.

Class ids are remapped to contiguous YOLO ids in order of first appearance (as in
v0.1). One failed image never fails the job: it is marked `failed` and logged.
See docs: 05-model-wrappers and 02-roboflow-workflow.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.core.logging import redact
from app.pipeline.errors import StageFailure
from app.pipeline.registry import register_stage
from app.pipeline.stage import JobContext, PlanContext, PlanWarning, Stage, StagePlan
from app.services.models.catalog import loader
from app.services.models.detect.factory import build_detector
from app.shared.types import Detection, DetectParams, Item


class DetectConfig(BaseModel):
    """Config of the detect stage.

    `conf` is applied by the detector (for Roboflow it is a workflow parameter);
    `classes` and `per_class_conf` filter the returned detections afterwards.
    """

    model_ref: str = "roboflow:default"
    classes: list[str] | None = None
    conf: float | None = Field(default=None, ge=0, le=1)
    per_class_conf: dict[str, float] | None = None
    iou: float | None = Field(default=None, ge=0, le=1)
    device: str = "auto"
    include_empty: bool | None = None
    prompts: list[str] | None = None  # open-vocabulary models: the objects to find
    text_conf: float | None = Field(default=None, ge=0, le=1)  # Grounding DINO text threshold
    refine: str | None = None  # catalog id of a SAM model that tightens the boxes
    roboflow: dict[str, Any] | None = None


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    """Append one JSON record to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


@register_stage
class DetectStage(Stage):
    """Annotate images with a detector."""

    name = "detect"
    tag = "#detect"
    Config = DetectConfig

    def plan(self, ctx: PlanContext, items_in: int) -> StagePlan:
        """Estimate about one second per image for the online source."""
        assert isinstance(self.config, DetectConfig)
        warnings: list[PlanWarning] = []
        if self.config.model_ref.startswith("roboflow:"):
            warnings.append(
                PlanWarning(code="roboflow_upload", message="Images are uploaded to Roboflow for annotation.")
            )
        if self.config.model_ref.startswith("catalog:"):
            entry = loader.find(self.config.model_ref.removeprefix("catalog:"))
            if entry is not None and entry.license.group == "agpl":
                warnings.append(
                    PlanWarning(code="agpl_model", message=f"{entry.name} is AGPL-3.0. {entry.license.note}")
                )
        return StagePlan(items_out=items_in, est_seconds=1.0 * items_in, est_ram_mb=300, warnings=warnings)

    def run(self, ctx: JobContext, items: list[Item]) -> list[Item]:
        """Detect on every `ok` item and remap class ids."""
        assert isinstance(self.config, DetectConfig)
        config = self.config
        log = ctx.stage_logger(self.name)
        include_empty = ctx.settings.include_empty_labels if config.include_empty is None else config.include_empty
        params = DetectParams(conf=config.conf, iou=config.iou, classes=config.classes, device=config.device)
        raw_path = ctx.job_dir / "detect" / "raw.jsonl"
        class_ids: dict[str, int] = {}
        class_names: list[str] = []

        detector = (ctx.detector_factory or build_detector)(config, ctx)
        info = detector.info()
        ctx.state["detector"] = {
            "name": info.name,
            "source": info.source,
            "runtime": info.runtime,
            "device": info.device,
        }
        log.info(f"detector ready: {info.name}", data={"event": "detector_ready"})
        targets = [item for item in items if item.status == "ok"]
        try:
            for index, item in enumerate(targets, start=1):
                ctx.check_cancelled()
                ctx.progress(self.name, index, len(targets))
                try:
                    found = detector.predict(Path(item.path), params)
                except StageFailure:  # the detector itself is gone: fail the job, not image by image
                    raise
                except Exception as error:  # a remote or model failure must not stop the batch
                    item.status, item.reason = "failed", "predict_failed"
                    _append_jsonl(
                        raw_path, {"image": item.name, "error": redact(str(error)), "error_type": type(error).__name__}
                    )
                    log.error(
                        f"predict failed: {error}",
                        image=item.name,
                        item_id=item.item_id,
                        data={"event": "workflow_failed", "error_type": type(error).__name__},
                    )
                    continue
                raw = getattr(detector, "last_raw", None)
                if raw is not None:
                    _append_jsonl(raw_path, {"image": item.name, "result": raw})

                kept = self._filter(found, config)
                if not kept and not include_empty:
                    item.status, item.reason = "skipped", "no_detections"
                    log.warning(
                        "skipped, no detections",
                        image=item.name,
                        item_id=item.item_id,
                        data={"event": "skipped_no_detections"},
                    )
                    continue
                item.detections = [self._remap(det, class_ids, class_names) for det in kept]
                item.history.append({"stage": self.name, "op": "detect", "model": config.model_ref})
                summary = ", ".join(sorted({det.class_name for det in kept})) or "none"
                log.info(
                    f"{len(kept)} detections ({summary})",
                    image=item.name,
                    item_id=item.item_id,
                    data={"event": "detected", "count": len(kept)},
                )
        finally:
            detector.close()
        ctx.state["classes"] = class_names
        return items

    @staticmethod
    def _filter(detections: list[Detection], config: DetectConfig) -> list[Detection]:
        """Apply the optional class list and per-class confidence thresholds."""
        kept = detections
        if config.classes:
            allowed = set(config.classes)
            kept = [det for det in kept if det.class_name in allowed]
        if config.per_class_conf:
            kept = [det for det in kept if det.score >= config.per_class_conf.get(det.class_name, 0.0)]
        return kept

    @staticmethod
    def _remap(detection: Detection, class_ids: dict[str, int], class_names: list[str]) -> Detection:
        """Return the detection with a contiguous class id (first appearance order)."""
        if detection.class_name not in class_ids:
            class_ids[detection.class_name] = len(class_names)
            class_names.append(detection.class_name)
        return detection.model_copy(update={"class_id": class_ids[detection.class_name]})
