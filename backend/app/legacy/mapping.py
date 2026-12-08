"""Maps v0.2 job rows and log records to the v0.1 shapes the old frontend understands."""

from __future__ import annotations

import json
from typing import Any

from app.services.jobs.models import Job

_STATUS = {
    "queued": "processing",
    "running": "running",
    "completed": "completed",
    "failed": "failed",
    "cancelled": "failed",
}

# `data.event` of a v0.2 log record -> the exact v0.1 message the old UI looks for.
_MESSAGES = {
    "job_started": "Job started",
    "normalized": "Normalized image to JPG",
    "duplicate": "Skipped exact duplicate image",
    "detected": "Wrote YOLO labels",
    "skipped_no_detections": "Skipped image with no detections",
    "workflow_failed": "Roboflow workflow failed",
    "job_completed": "Job completed",
}


def legacy_status(job: Job) -> str:
    """Return the v0.1 status string for a job row."""
    return _STATUS.get(job.status, "running")


def _runtime_config(definition: dict[str, Any]) -> dict[str, Any]:
    """Non-secret effective config, as v0.1 reported it in the summary."""
    config: dict[str, Any] = {}
    for stage in definition.get("stages", []):
        settings = stage.get("config", {})
        if stage["name"] == "detect":
            block = settings.get("roboflow") or {}
            config.update(
                roboflow_workspace_name=block.get("workspace_name"),
                roboflow_workflow_id=block.get("workflow_id"),
                roboflow_use_cache=block.get("use_cache"),
                roboflow_confidence=settings.get("conf"),
            )
        elif stage["name"] == "split":
            config.update(
                train_ratio=settings.get("train"), val_ratio=settings.get("val"), test_ratio=settings.get("test")
            )
    return config


def legacy_summary(job: Job) -> dict[str, Any]:
    """Return the v0.1 summary for a finished job and `{}` while it is queued or running."""
    if job.status in ("queued", "running"):
        return {}
    stored = json.loads(job.summary_json) if job.summary_json else {}
    runtime_config = _runtime_config(json.loads(job.definition_json))
    if job.status == "completed":
        summary = {key: value for key, value in stored.items() if key != "timings_s"}
        summary["runtime_config"] = runtime_config
        return summary
    return {
        "status": "failed",
        "error": stored.get("error", "cancelled" if job.status == "cancelled" else "job failed"),
        "input_images": 0,
        "processed_images": 0,
        "duplicate_images": 0,
        "failed_images": 0,
        "skipped_images": 0,
        "classes": [],
        "train_count": 0,
        "valid_count": 0,
        "test_count": 0,
        "runtime_config": runtime_config,
    }


def legacy_logs(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert v0.2 records to v0.1 log lines, keeping only what the old UI shows."""
    lines: list[dict[str, Any]] = []
    for record in records:
        data = record.get("data") or {}
        event = data.get("event")
        message = _MESSAGES.get(str(event))
        if message is None:
            if record["level"] in ("warning", "error"):
                message = record["message"]
            else:
                continue
        line: dict[str, Any] = {"timestamp": record["ts"], "level": record["level"], "message": message}
        if record.get("image"):
            line["image"] = record["image"]
        if event == "detected":
            line["detections"] = data.get("count")
        if event == "job_completed":
            line.update({key: value for key, value in data.items() if key != "event"})
        lines.append(line)
    return lines
