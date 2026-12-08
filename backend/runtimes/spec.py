"""Runtime-side view of a model spec: plain dataclasses built from the JSON the worker sends in `load`.

The worker resolves every path to an absolute one before sending, so nothing here touches the app's
database or settings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class InputConfig:
    """How an image becomes the model input tensor."""

    size: tuple[int, int] = (640, 640)  # (height, width)
    resize: str = "letterbox"
    pad_value: int = 114
    color: str = "rgb"
    scale: float = 1 / 255
    mean: tuple[float, float, float] = (0.0, 0.0, 0.0)
    std: tuple[float, float, float] = (1.0, 1.0, 1.0)
    layout: str = "nchw"
    dtype: str = "float32"

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, **defaults: Any) -> InputConfig:
        """Build from the spec's `input` block; `defaults` override the dataclass defaults when keys are absent."""
        merged = {**defaults, **(data or {})}
        known = {key: value for key, value in merged.items() if key in cls.__dataclass_fields__}
        for key in ("size", "mean", "std"):
            if key in known:
                known[key] = tuple(known[key])
        return cls(**known)


@dataclass
class OutputConfig:
    """Decoder choice and flags."""

    layout: str = "yolo_v8"
    normalized_boxes: bool = False
    end_to_end: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> OutputConfig:
        """Build from the spec's `output` block."""
        known = {key: value for key, value in (data or {}).items() if key in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class RuntimeSpec:
    """Everything a runner needs to load one model.

    Attributes:
        format: Spec format name (`onnx`, `tflite`, ...).
        path: Absolute path of the model file or folder.
        classes: Class names, or `None` for open-vocabulary models.
        input: Input preprocessing.
        output: Decoder configuration.
        adapter_path: Absolute path of `adapter.py` (adapter format only).
        adapter_sha256: Pinned hash of the adapter the user confirmed.
        extra: Free-form extras (for example `variant` for RF-DETR).
    """

    format: str
    path: Path
    classes: list[str] | None = None
    input: InputConfig = field(default_factory=InputConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    adapter_path: Path | None = None
    adapter_sha256: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    has_input: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RuntimeSpec:
        """Parse the `spec` object of a `load` request.

        Raises:
            KeyError: If `format` or `path` is missing.
        """
        classes = data.get("classes")
        adapter = data.get("adapter") or {}
        tf_style = data["format"] in {"tf_savedmodel", "keras", "tflite"}
        return cls(
            format=data["format"],
            path=Path(data["path"]),
            classes=None if classes in (None, "open") else [str(name) for name in classes],
            input=InputConfig.from_dict(data.get("input"), layout="nhwc" if tf_style else "nchw"),
            output=OutputConfig.from_dict(data.get("output")),
            adapter_path=Path(adapter["path"]) if adapter.get("path") else None,
            adapter_sha256=adapter.get("sha256"),
            extra=dict(data.get("extra") or {}),
            has_input=data.get("input") is not None,
        )
