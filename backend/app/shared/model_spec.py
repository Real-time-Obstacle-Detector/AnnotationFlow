"""`ModelSpec`: the description of one runnable model, identical to `model.yaml` v1.

Catalog entries and custom models both resolve to a `ModelSpec` before they reach a runtime
host. The spec says which file to load, which class names it predicts and how pixels go in
and tensors come out (letterbox, colour order, scale, layout, decoder). See docs:
04-custom-models/MODEL-SPEC and 05-model-wrappers/ARCHITECTURE section 3.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ModelFormat = Literal[
    "ultralytics_pt",
    "torchscript",
    "torch_adapter",
    "rfdetr",
    "onnx",
    "hf_detector",
    "hf_grounding_dino",
    "hf_owlv2",
    "hf_florence2",
    "hf_sam2",
    "tf_savedmodel",
    "keras",
    "tflite",
]
RuntimeName = Literal["rt-onnx", "rt-torch", "rt-transformers", "rt-tf"]
OutputLayout = Literal["yolo_v8", "yolo_e2e", "yolo_v5", "yolox", "detr", "ssd", "framework"]

FORMAT_RUNTIME: dict[str, RuntimeName] = {
    "ultralytics_pt": "rt-torch",
    "torchscript": "rt-torch",
    "torch_adapter": "rt-torch",
    "rfdetr": "rt-torch",
    "onnx": "rt-onnx",
    "hf_detector": "rt-transformers",
    "hf_grounding_dino": "rt-transformers",
    "hf_owlv2": "rt-transformers",
    "hf_florence2": "rt-transformers",
    "hf_sam2": "rt-transformers",
    "tf_savedmodel": "rt-tf",
    "keras": "rt-tf",
    "tflite": "rt-tf",
}
# Formats whose runner is a FrameworkRunner (the library does its own pre/post-processing).
FRAMEWORK_FORMATS = frozenset(
    {"ultralytics_pt", "torch_adapter", "rfdetr", "hf_detector", "hf_grounding_dino", "hf_owlv2", "hf_florence2"}
)
TENSOR_FORMATS = frozenset({"torchscript", "onnx", "tf_savedmodel", "keras", "tflite"})
RUNTIME_NAMES: tuple[RuntimeName, ...] = ("rt-onnx", "rt-torch", "rt-tf", "rt-transformers")


class InputSpec(BaseModel):
    """How an image becomes the model's input tensor."""

    model_config = ConfigDict(extra="forbid")

    size: tuple[int, int] = Field(default=(640, 640), description="Input size as [height, width].")
    resize: Literal["letterbox", "stretch", "none"] = "letterbox"
    pad_value: int = Field(default=114, ge=0, le=255)
    color: Literal["rgb", "bgr"] = "rgb"
    scale: float = Field(default=1 / 255, gt=0)
    mean: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    std: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0], min_length=3, max_length=3)
    layout: Literal["nchw", "nhwc"] = "nchw"
    dtype: Literal["float32", "float16", "uint8", "int8"] = "float32"

    @model_validator(mode="after")
    def _check(self) -> InputSpec:
        """Sizes must be positive and std must not contain zeros."""
        if min(self.size) < 1:
            raise ValueError("input.size must be positive")
        if any(value == 0 for value in self.std):
            raise ValueError("input.std must not contain zero")
        return self


class OutputSpec(BaseModel):
    """How raw output tensors become boxes (the decoder name and its flags)."""

    model_config = ConfigDict(extra="forbid")

    layout: OutputLayout = "yolo_v8"
    normalized_boxes: bool = False
    end_to_end: bool = False


class FilesSpec(BaseModel):
    """Files of the model, relative to the yaml file (or absolute for linked models)."""

    model_config = ConfigDict(extra="forbid")

    model: str
    adapter: str | None = None
    sha256: dict[str, str] = Field(default_factory=dict)


class DefaultsSpec(BaseModel):
    """Default post-processing parameters (D26: confidence and NMS IoU only)."""

    model_config = ConfigDict(extra="forbid")

    conf: float = Field(default=0.25, ge=0, le=1)
    iou: float = Field(default=0.7, ge=0, le=1)
    max_det: int = Field(default=300, ge=1, le=10000)


class ModelSpec(BaseModel):
    """One runnable model (the content of `model.yaml` v1)."""

    model_config = ConfigDict(extra="forbid")

    spec_version: Literal[1] = 1
    name: str = Field(min_length=1, max_length=120)
    format: ModelFormat
    runtime: RuntimeName | None = None
    files: FilesSpec
    classes: list[str] | Literal["open"]
    input: InputSpec | None = None
    output: OutputSpec | None = None
    variant: str | None = Field(default=None, description="Model size of formats that need it (RF-DETR).")
    defaults: DefaultsSpec = Field(default_factory=DefaultsSpec)
    notes: str = ""

    @model_validator(mode="after")
    def _check(self) -> ModelSpec:
        """Apply the validation rules of MODEL-SPEC.md and derive `runtime` from `format`."""
        expected = FORMAT_RUNTIME[self.format]
        if self.runtime is not None and self.runtime != expected:
            raise ValueError(f"format '{self.format}' runs in '{expected}', not '{self.runtime}'")
        self.runtime = expected
        if self.classes != "open":
            if not self.classes:
                raise ValueError("classes must not be empty for a closed-set model")
            if any(not isinstance(name, str) or not name.strip() for name in self.classes):
                raise ValueError("class names must be non-empty text")
            if len(set(self.classes)) != len(self.classes):
                raise ValueError("class names must be unique")
        if self.output is not None and self.output.layout == "framework" and self.format not in FRAMEWORK_FORMATS:
            raise ValueError(f"output.layout 'framework' is not valid for format '{self.format}'")
        if self.format == "torch_adapter" and not self.files.adapter:
            raise ValueError("format 'torch_adapter' requires files.adapter")
        if self.format in TENSOR_FORMATS and self.output is not None and self.output.layout == "framework":
            raise ValueError(f"format '{self.format}' needs a decoder layout, not 'framework'")
        return self

    @property
    def is_tensor_format(self) -> bool:
        """Whether the runner is a `TensorRunner` that decodes raw tensors."""
        return self.format in TENSOR_FORMATS

    @property
    def class_list(self) -> list[str]:
        """Class names, or an empty list for open-vocabulary specs."""
        return [] if self.classes == "open" else list(self.classes)

    def with_tensor_defaults(self) -> ModelSpec:
        """Return a copy where tensor formats have `input` and `output` filled with the documented defaults.

        TensorFlow formats default to NHWC; every other format defaults to NCHW.
        """
        if not self.is_tensor_format:
            return self
        layout = "nhwc" if self.format in {"tf_savedmodel", "keras", "tflite"} else "nchw"
        return self.model_copy(
            update={
                "input": self.input or InputSpec(layout=layout),
                "output": self.output or OutputSpec(),
            }
        )


def model_spec_schema() -> dict[str, Any]:
    """Return the JSON schema of `ModelSpec` (shared with the frontend form and the docs)."""
    return ModelSpec.model_json_schema()
