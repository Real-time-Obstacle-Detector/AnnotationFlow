"""WR-01: `ModelSpec` validation rules, derived runtime, defaults and JSON schema export; shared post-processing."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.shared.model_spec import FORMAT_RUNTIME, ModelSpec, model_spec_schema
from app.shared.postprocess import RawDetection, finalize


def make_spec(**overrides: object) -> ModelSpec:
    """A valid ONNX spec with optional overrides."""
    base: dict[str, object] = {
        "name": "demo",
        "format": "onnx",
        "files": {"model": "best.onnx"},
        "classes": ["person", "stairs"],
    }
    base.update(overrides)
    return ModelSpec.model_validate(base)


def test_runtime_is_derived_from_format() -> None:
    for fmt, runtime in FORMAT_RUNTIME.items():
        extra: dict[str, object] = {"format": fmt}
        if fmt == "torch_adapter":
            extra["files"] = {"model": "w.pt", "adapter": "adapter.py"}
        assert make_spec(**extra).runtime == runtime


def test_runtime_mismatch_is_rejected() -> None:
    with pytest.raises(ValidationError, match="runs in 'rt-onnx'"):
        make_spec(runtime="rt-torch")


def test_closed_set_needs_classes() -> None:
    with pytest.raises(ValidationError, match="must not be empty"):
        make_spec(classes=[])
    with pytest.raises(ValidationError, match="unique"):
        make_spec(classes=["a", "a"])
    assert make_spec(format="ultralytics_pt", classes="open").class_list == []


def test_framework_layout_only_for_framework_formats() -> None:
    with pytest.raises(ValidationError, match="not valid for format"):
        make_spec(output={"layout": "framework"})
    assert make_spec(format="ultralytics_pt", output={"layout": "framework"}).output is not None


def test_adapter_requires_adapter_file() -> None:
    with pytest.raises(ValidationError, match="requires files.adapter"):
        make_spec(format="torch_adapter")


def test_unknown_keys_are_rejected() -> None:
    with pytest.raises(ValidationError):
        make_spec(surprise=1)


def test_tensor_defaults_follow_framework_family() -> None:
    onnx = make_spec().with_tensor_defaults()
    assert onnx.input is not None and onnx.input.layout == "nchw" and onnx.output is not None
    tflite = make_spec(format="tflite").with_tensor_defaults()
    assert tflite.input is not None and tflite.input.layout == "nhwc"
    assert tflite.input.scale == pytest.approx(1 / 255)


def test_json_schema_export() -> None:
    schema = model_spec_schema()
    assert schema["title"] == "ModelSpec"
    assert {"name", "format", "files", "classes"} <= set(schema["required"])


def test_finalize_filters_clips_and_sorts() -> None:
    raw = [
        RawDetection(-5, -5, 50, 40, 0.9, 0, "a"),
        RawDetection(10, 10, 11, 30, 0.95, 0, "a"),  # one pixel wide: dropped
        RawDetection(0, 0, 20, 20, 0.2, 1, "b"),  # below conf
        RawDetection(0, 0, 30, 30, 0.6, 1, "b"),
        RawDetection(0, 0, 30, 30, 0.7, 2, "c"),  # class not selected
    ]
    result = finalize(raw, 100, 80, conf=0.3, classes=["a", "b"])
    assert [(d.class_name, d.score) for d in result] == [("a", 0.9), ("b", 0.6)]
    assert (result[0].x1, result[0].y1) == (0.0, 0.0)
