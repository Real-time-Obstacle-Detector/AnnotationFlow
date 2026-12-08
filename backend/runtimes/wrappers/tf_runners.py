"""TensorFlow-family runners (rt-tf): `SavedModelRunner`, `KerasRunner` and `TFLiteRunner` (ai-edge-litert)."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from runtimes.datatypes import RunnerInfo
from runtimes.devices import select_tf_device
from runtimes.wrappers.base import ModelLoadError, PredictError, TensorRunner


def _to_numpy_list(result: Any) -> list[np.ndarray]:
    """Flatten a tensor, list or dict of tensors (TF or Keras) into numpy arrays in order."""
    if isinstance(result, dict):
        return [np.asarray(value) for value in result.values()]
    if isinstance(result, (list, tuple)):
        return [np.asarray(value) for value in result]
    return [np.asarray(result)]


def _require_classes(runner: TensorRunner) -> None:
    """TensorFlow formats carry no class names, so the spec must provide them."""
    if not runner.class_names:
        raise ModelLoadError("the spec must list class names for TensorFlow formats")


class SavedModelRunner(TensorRunner):
    """`tf.saved_model.load` and the `serving_default` signature."""

    name = "savedmodel"
    formats = ("tf_savedmodel",)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.tf: Any = None
        self.fn: Any = None
        self.input_name = ""
        self._output_names: tuple[str, ...] = ()
        self._model: Any = None

    def output_names(self) -> tuple[str, ...]:
        """Signature output keys."""
        return self._output_names

    def load(self) -> RunnerInfo:
        """Load the folder and its serving signature."""
        try:
            import tensorflow as tf
        except ImportError as error:
            raise ModelLoadError("tensorflow is not installed in this runtime env") from error
        _require_classes(self)
        self.tf = tf
        selection = select_tf_device(self.requested_device, bool(tf.config.list_physical_devices("GPU")))
        try:
            self._model = tf.saved_model.load(str(self.spec.path))
            self.fn = self._model.signatures["serving_default"]
        except Exception as error:
            raise ModelLoadError(f"SavedModel could not be loaded from '{self.spec.path.name}': {error}") from error
        self.input_name = next(iter(self.fn.structured_input_signature[1]))
        self._output_names = tuple(self.fn.structured_outputs)
        info = RunnerInfo(
            classes=self.class_names,
            input_size=list(self.spec.input.size),
            device=selection.device,
            fallback=selection.fallback,
        )
        info.warmup_ms = self.warmup(self.spec.input.size)
        return info

    def forward(self, batch: np.ndarray) -> list[np.ndarray]:
        """Call the signature with the input tensor."""
        try:
            result = self.fn(**{self.input_name: self.tf.constant(batch)})
        except Exception as error:
            raise PredictError(f"SavedModel call failed: {error}") from error
        return _to_numpy_list(result)


class KerasRunner(TensorRunner):
    """`keras.models.load_model(path, compile=False)` for `.keras` and `.h5` files."""

    name = "keras"
    formats = ("keras",)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.model: Any = None

    def load(self) -> RunnerInfo:
        """Load the model without compiling it."""
        try:
            import keras
        except ImportError as error:
            raise ModelLoadError("keras is not installed in this runtime env") from error
        _require_classes(self)
        try:
            self.model = keras.models.load_model(str(self.spec.path), compile=False)
        except Exception as error:
            raise ModelLoadError(f"Keras could not load '{self.spec.path.name}': {error}") from error
        info = RunnerInfo(classes=self.class_names, input_size=list(self.spec.input.size), device="cpu")
        info.warmup_ms = self.warmup(self.spec.input.size)
        return info

    def forward(self, batch: np.ndarray) -> list[np.ndarray]:
        """Call the model in inference mode."""
        try:
            return _to_numpy_list(self.model(batch, training=False))
        except Exception as error:
            raise PredictError(f"Keras call failed: {error}") from error


def quantize(batch: np.ndarray, scale: float, zero_point: int, dtype: Any) -> np.ndarray:
    """Quantise a float batch with `(scale, zero_point)` to an integer dtype, saturating."""
    info = np.iinfo(dtype)
    return np.clip(np.round(batch / scale + zero_point), info.min, info.max).astype(dtype)


def dequantize(tensor: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """Convert an integer tensor back to float32 with `(tensor - zero_point) * scale`."""
    return (tensor.astype(np.float32) - zero_point) * scale


class TFLiteRunner(TensorRunner):
    """`ai_edge_litert.interpreter.Interpreter`, float and int8, with (de)quantisation from tensor details (D20)."""

    name = "tflite"
    formats = ("tflite",)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.interpreter: Any = None
        self.input_detail: dict[str, Any] = {}
        self.output_details: list[dict[str, Any]] = []

    def output_names(self) -> tuple[str, ...]:
        """Names of the output tensors."""
        return tuple(str(d["name"]) for d in self.output_details)

    def load(self) -> RunnerInfo:
        """Create the interpreter (CPU, XNNPACK where the build has it) and read tensor details."""
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError as error:
            raise ModelLoadError("ai-edge-litert is not installed in this runtime env") from error
        _require_classes(self)
        try:
            self.interpreter = Interpreter(model_path=str(self.spec.path), num_threads=os.cpu_count() or 1)
            self.interpreter.allocate_tensors()
        except Exception as error:
            raise ModelLoadError(f"TFLite could not load '{self.spec.path.name}': {error}") from error
        self.input_detail = self.interpreter.get_input_details()[0]
        self.output_details = list(self.interpreter.get_output_details())
        shape = [int(x) for x in self.input_detail["shape"]]
        if not self.spec.has_input and len(shape) == 4:
            self.spec.input.size = (shape[1], shape[2]) if self.spec.input.layout == "nhwc" else (shape[2], shape[3])
        self.spec.input.dtype = "float32"  # quantised inputs are produced from the float batch in `forward`
        info = RunnerInfo(
            classes=self.class_names,
            input_size=list(self.spec.input.size),
            device="cpu",
            extra={"quantized_input": np.dtype(self.input_detail["dtype"]).kind in "iu"},
        )
        info.warmup_ms = self.warmup(self.spec.input.size)
        return info

    def forward(self, batch: np.ndarray) -> list[np.ndarray]:
        """Quantise the input if the model wants integers, invoke, and dequantise integer outputs."""
        detail = self.input_detail
        dtype = np.dtype(detail["dtype"])
        scale, zero_point = detail.get("quantization", (0.0, 0))
        try:
            if dtype.kind in "iu" and scale:
                batch = quantize(batch, float(scale), int(zero_point), dtype)
            else:
                batch = batch.astype(dtype, copy=False)
            self.interpreter.set_tensor(detail["index"], batch)
            self.interpreter.invoke()
            outputs: list[np.ndarray] = []
            for out in self.output_details:
                value = np.asarray(self.interpreter.get_tensor(out["index"]))
                out_scale, out_zero = out.get("quantization", (0.0, 0))
                outputs.append(
                    dequantize(value, float(out_scale), int(out_zero))
                    if value.dtype.kind in "iu" and out_scale
                    else value
                )
        except Exception as error:
            raise PredictError(f"TFLite invoke failed: {error}") from error
        return outputs

    def close(self) -> None:
        """Drop the interpreter."""
        self.interpreter = None
