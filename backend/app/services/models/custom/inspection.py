"""`POST /models/custom/inspect` (CM-02 to CM-04): sniff a path and suggest a spec the user can confirm.

Cheap facts are read in the core env without executing anything. When the matching runtime env is installed, the
host adds what only the framework can see. Formats whose loading can execute code from the file (Ultralytics and
Keras) are only opened after the user agreed (`deep: true`). Docs: 04-custom-models/API.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import Engine

from app.core.config import Settings
from app.core.errors import ApiError
from app.services.models.custom import guess, sniff, trust
from app.services.models.custom.schemas import AdapterSummary, Confidence, Facts, InspectOut, InspectRequest
from app.services.models.runtimes import controller as runtimes
from app.services.models.runtimes.host_client import HostError, RuntimeHostClient
from app.services.models.runtimes.launcher import launch_for
from app.shared.model_spec import FORMAT_RUNTIME, TENSOR_FORMATS

AUTO_PROBE = frozenset({"onnx", "tflite", "tf_savedmodel", "torchscript"})
CONSENT_PROBE = frozenset({"ultralytics_pt", "keras"})
# Loading these runs code stored in the file, so registering them needs an explicit opt-in.
EXECUTES_CODE = frozenset({"ultralytics_pt", "rfdetr", "keras"})
TF_FORMATS = frozenset({"tf_savedmodel", "keras", "tflite"})


def existing_path(raw: str) -> Path:
    """Expand and resolve a user path.

    Raises:
        ApiError: `404 path_not_found`.
    """
    path = Path(raw).expanduser()
    if not path.exists():
        raise ApiError("path_not_found", f"'{path}' does not exist.", 404, {"path": raw})
    return path.resolve()


def sniff_or_raise(path: Path, hint: str | None) -> sniff.Sniffed:
    """Sniff a path, turning sniffer failures into API errors.

    Raises:
        ApiError: `415 format_unknown` or `422 state_dict_needs_adapter`.
    """
    try:
        return sniff.sniff(path, hint)
    except sniff.StateDictNeedsAdapter as error:
        raise ApiError("state_dict_needs_adapter", str(error), 422, {"path": str(path)}) from error
    except sniff.FormatUnknown as error:
        raise ApiError("format_unknown", str(error), 415, {"path": str(path)}) from error


def probe(settings: Settings, runtime: str, fmt: str, path: Path) -> dict[str, Any]:
    """Ask a short-lived runtime host for the facts of a model file."""
    client = RuntimeHostClient(launch_for(settings, runtime))
    try:
        client.start()
        facts: dict[str, Any] = client.request("inspect", format=fmt, path=str(path))["facts"]
        return facts
    finally:
        client.stop()


def input_size(facts: dict[str, Any]) -> tuple[int, int] | None:
    """`(height, width)` from the first input shape, or from the exporter's `imgsz` metadata."""
    inputs = facts.get("inputs") or []
    shape = list(inputs[0].get("shape") or []) if inputs else []
    if len(shape) == 4:
        height, width = (shape[2], shape[3]) if shape[1] == 3 else (shape[1], shape[2])
        if isinstance(height, int) and isinstance(width, int) and height > 0 and width > 0:
            return height, width
    imgsz: Any = facts.get("imgsz") or (facts.get("metadata") or {}).get("imgsz")
    numbers = [int(part) for part in str(imgsz or "").strip("[]() ").split(",") if part.strip().isdigit()]
    if not numbers or numbers[0] < 1:
        return None
    return numbers[0], numbers[-1]


def _input_block(fmt: str, facts: dict[str, Any], size: tuple[int, int] | None) -> dict[str, Any]:
    """Suggested `input` block of a tensor format (Ultralytics export defaults)."""
    inputs = facts.get("inputs") or []
    shape = list(inputs[0].get("shape") or []) if inputs else []
    layout = "nhwc" if fmt in TF_FORMATS else "nchw"
    if len(shape) == 4 and shape[1] == 3:
        layout = "nchw"
    elif len(shape) == 4 and shape[3] == 3:
        layout = "nhwc"
    return {
        "size": list(size or (640, 640)),
        "resize": "letterbox",
        "pad_value": 114,
        "color": "rgb",
        "scale": 1 / 255,
        "mean": [0, 0, 0],
        "std": [1, 1, 1],
        "layout": layout,
        "dtype": "float32",
    }


def inspect(settings: Settings, engine: Engine, request: InspectRequest) -> InspectOut:
    """Sniff a model path and build the suggested spec.

    Raises:
        ApiError: `404 path_not_found`, `415 format_unknown`, `422 state_dict_needs_adapter` or `422 adapter_invalid`.
    """
    path = existing_path(request.path)
    hint = "torch_adapter" if request.adapter_path else request.framework_hint
    found = sniff_or_raise(path, hint)
    fmt = found.format
    runtime = FORMAT_RUNTIME[fmt]
    status, _ = runtimes.status_of(settings, engine, runtime)
    facts: dict[str, Any] = dict(found.facts)
    warnings = list(found.warnings)
    adapter = None
    if request.adapter_path:
        adapter = AdapterSummary.model_validate(trust.adapter_summary(existing_path(request.adapter_path)))

    wants_probe = fmt in AUTO_PROBE or (fmt in CONSENT_PROBE and request.deep)
    complete = fmt == "onnx" and bool(facts.get("outputs"))  # the header reader already has everything
    if wants_probe and not complete:
        if status == "ready":
            try:
                deeper = probe(settings, runtime, fmt, path)
                facts.update({key: value for key, value in deeper.items() if value})
            except HostError as error:
                warnings.append(f"The {runtime} runtime could not read the model: {error.message}")
        elif fmt != "torchscript":
            warnings.append(f"Install {runtime} to read the shapes and class names from this file.")

    metadata = {str(key): str(value) for key, value in (facts.get("metadata") or {}).items()}
    classes = [str(name) for name in facts.get("classes") or []] or guess.parse_names(metadata.get("names"))
    size = input_size(facts)
    suggestion: dict[str, Any] = {
        "spec_version": 1,
        "name": path.stem or path.name,
        "format": fmt,
        "runtime": runtime,
        "files": {"model": path.name, "adapter": "adapter.py" if fmt == "torch_adapter" else None},
        "classes": classes,
        "defaults": {"conf": 0.25, "iou": 0.7, "max_det": 300},
    }
    layout_confidence: guess.Confidence = "certain"
    reason = "the library of this format does its own post-processing"
    if fmt in TENSOR_FORMATS:
        outputs = list(facts.get("outputs") or [])
        suggested = guess.guess_output(outputs, metadata, fmt, len(classes) or None, size)
        layout_confidence = suggested.confidence
        reason = suggested.reason or "the outputs could not be read; pick the layout yourself"
        suggestion["input"] = _input_block(fmt, facts, size)
        suggestion["output"] = {
            "layout": suggested.layout or "yolo_v8",
            "normalized_boxes": suggested.normalized_boxes,
            "end_to_end": suggested.end_to_end,
        }
    else:
        suggestion["output"] = {"layout": "framework", "normalized_boxes": False, "end_to_end": False}

    return InspectOut(
        format=fmt,
        runtime=runtime,
        runtime_status=status,
        facts=Facts.model_validate(
            {
                "inputs": facts.get("inputs") or [],
                "outputs": facts.get("outputs") or [],
                "metadata": metadata,
                "classes": classes,
            }
        ),
        suggested_spec=suggestion,
        confidence=Confidence(
            format="certain" if found.confidence == "certain" else "likely", layout=layout_confidence
        ),
        layout_reason=reason,
        warnings=warnings,
        adapter=adapter,
        can_probe=fmt in CONSENT_PROBE and not request.deep and status == "ready",
        needs_code_trust=fmt in EXECUTES_CODE,
    )
