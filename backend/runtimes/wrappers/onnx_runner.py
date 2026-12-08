"""`OnnxRunner` (rt-onnx): ONNX Runtime session plus a decoder."""

from __future__ import annotations

import ast
from typing import Any

import numpy as np

from runtimes.datatypes import RunnerInfo
from runtimes.devices import select_onnx_providers
from runtimes.spec import InputConfig
from runtimes.wrappers.base import ModelLoadError, PredictError, TensorRunner


def parse_ultralytics_names(raw: str) -> list[str]:
    """Parse the `names` metadata of an Ultralytics export (`{0: 'a', 1: 'b'}`) into an ordered list."""
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return []
    if isinstance(value, dict):
        return [str(value[key]) for key in sorted(value)]
    if isinstance(value, (list, tuple)):
        return [str(name) for name in value]
    return []


class OnnxRunner(TensorRunner):
    """Runs `.onnx` files. Providers follow the device order of ARCHITECTURE section 4."""

    name = "onnx"
    formats = ("onnx",)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.session: Any = None
        self.input_name = ""
        self.input_dtype: Any = np.float32
        self._output_names: tuple[str, ...] = ()

    def output_names(self) -> tuple[str, ...]:
        """Names of the session outputs."""
        return self._output_names

    def load(self) -> RunnerInfo:
        """Create the session, fill missing input/class info from the model and warm up once."""
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise ModelLoadError("onnxruntime is not installed in this runtime env") from error
        selection = select_onnx_providers(self.requested_device, ort.get_available_providers())
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            self.session = ort.InferenceSession(str(self.spec.path), options, providers=list(selection.providers))
        except Exception as error:
            raise ModelLoadError(f"ONNX Runtime could not load '{self.spec.path.name}': {error}") from error
        first = self.session.get_inputs()[0]
        self.input_name = first.name
        self.input_dtype = np.float16 if "float16" in first.type else np.float32
        self._output_names = tuple(out.name for out in self.session.get_outputs())
        self._fill_from_model(first.shape)
        used = self.session.get_providers()[0]
        device = {
            "CPUExecutionProvider": "cpu",
            "CoreMLExecutionProvider": "coreml",
            "CUDAExecutionProvider": "cuda",
        }.get(used, used)
        info = RunnerInfo(
            classes=self.class_names,
            input_size=list(self.spec.input.size),
            device=device,
            fallback=selection.fallback,
        )
        info.warmup_ms = self.warmup(self.spec.input.size)
        return info

    def _fill_from_model(self, shape: list[Any]) -> None:
        """Take the static input size and the `names` metadata from the model when the spec leaves them out."""
        cfg = self.spec.input
        height, width = (shape[2], shape[3]) if cfg.layout == "nchw" and len(shape) == 4 else (None, None)
        if cfg.layout == "nhwc" and len(shape) == 4:
            height, width = shape[1], shape[2]
        if not self.spec.has_input and isinstance(height, int) and isinstance(width, int):
            self.spec.input = InputConfig(**{**cfg.__dict__, "size": (height, width)})
        self.spec.input.dtype = "float16" if self.input_dtype == np.float16 else self.spec.input.dtype
        if not self.class_names:
            meta = self.session.get_modelmeta().custom_metadata_map
            self.class_names = parse_ultralytics_names(meta.get("names", ""))
        if not self.class_names:
            raise ModelLoadError("the spec has no classes and the model carries no `names` metadata")

    def forward(self, batch: np.ndarray) -> list[np.ndarray]:
        """Run the session."""
        try:
            outputs = self.session.run(None, {self.input_name: batch.astype(self.input_dtype, copy=False)})
        except Exception as error:
            raise PredictError(f"ONNX Runtime failed: {error}") from error
        return [np.asarray(out) for out in outputs]

    def close(self) -> None:
        """Drop the session."""
        self.session = None
