"""Parsing helpers for Roboflow Workflow responses (moved from the v0.1 job module).

A workflow answers with a list or dict; detections live under `detections` or
`predictions` as `{"image": {width, height}, "predictions": [...]}` where each
prediction has centre `x`, `y` and size `width`, `height` in pixels.
"""

from __future__ import annotations

from typing import Any


def first_result(workflow_result: Any) -> dict[str, Any]:
    """Return the first Roboflow result object from list or dict responses."""
    if isinstance(workflow_result, list):
        if not workflow_result:
            return {}
        first = workflow_result[0]
        return first if isinstance(first, dict) else {}
    return workflow_result if isinstance(workflow_result, dict) else {}


def compact_workflow_result(workflow_result: Any) -> Any:
    """Drop bulky visualization payloads before writing raw workflow logs."""
    if isinstance(workflow_result, list):
        return [compact_workflow_result(item) for item in workflow_result]
    if isinstance(workflow_result, dict):
        return {key: value for key, value in workflow_result.items() if key != "visualization"}
    return workflow_result


def detections_from_result(result: dict[str, Any]) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """Extract image metadata and prediction rows from a Roboflow result."""
    detections = result.get("detections") or result.get("predictions") or {}
    if not isinstance(detections, dict):
        return {"width": 0, "height": 0}, []

    image = detections.get("image", {})
    predictions = detections.get("predictions", [])
    if not isinstance(image, dict) or not isinstance(predictions, list):
        return {"width": 0, "height": 0}, []

    return (
        {"width": int(image.get("width") or 0), "height": int(image.get("height") or 0)},
        [prediction for prediction in predictions if isinstance(prediction, dict)],
    )
