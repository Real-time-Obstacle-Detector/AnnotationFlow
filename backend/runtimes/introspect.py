"""`inspect` op: read facts from a model file inside the runtime env that can open it (CM-03).

Each function imports its framework lazily and returns plain JSON-able facts:
`{inputs, outputs, metadata, classes?}`. The worker merges them into the inspect response.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from runtimes.wrappers.base import ModelLoadError
from runtimes.wrappers.onnx_runner import parse_ultralytics_names


def inspect_onnx(path: Path) -> dict[str, Any]:
    """Inputs, outputs and custom metadata of an ONNX file (CPU provider only, nothing is run)."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    meta = dict(session.get_modelmeta().custom_metadata_map)
    return {
        "inputs": [{"name": i.name, "shape": list(i.shape), "dtype": i.type} for i in session.get_inputs()],
        "outputs": [{"name": o.name, "shape": list(o.shape), "dtype": o.type} for o in session.get_outputs()],
        "metadata": meta,
        "classes": parse_ultralytics_names(meta.get("names", "")),
    }


def inspect_tflite(path: Path) -> dict[str, Any]:
    """Tensors and quantisation parameters of a TFLite file."""
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=str(path))
    interpreter.allocate_tensors()

    def describe(details: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "name": d["name"],
                "shape": [int(x) for x in d["shape"]],
                "dtype": str(getattr(d["dtype"], "__name__", d["dtype"])),
                "quantization": [float(d["quantization"][0]), int(d["quantization"][1])],
            }
            for d in details
        ]

    return {
        "inputs": describe(interpreter.get_input_details()),
        "outputs": describe(interpreter.get_output_details()),
        "metadata": {},
    }


def inspect_savedmodel(path: Path) -> dict[str, Any]:
    """Serving signature inputs and outputs of a SavedModel folder."""
    import tensorflow as tf

    model = tf.saved_model.load(str(path))
    signature = model.signatures["serving_default"]
    inputs = [
        {"name": spec.name or key, "shape": spec.shape.as_list(), "dtype": spec.dtype.name}
        for key, spec in signature.structured_input_signature[1].items()
    ]
    outputs = [
        {"name": key, "shape": list(spec.shape), "dtype": spec.dtype.name}
        for key, spec in signature.structured_outputs.items()
    ]
    return {"inputs": inputs, "outputs": outputs, "metadata": {}}


def inspect_keras(path: Path) -> dict[str, Any]:
    """Input and output shapes of a Keras model."""
    import keras

    model = keras.models.load_model(str(path), compile=False)
    return {
        "inputs": [{"name": t.name, "shape": list(t.shape), "dtype": str(t.dtype)} for t in model.inputs],
        "outputs": [{"name": t.name, "shape": list(t.shape), "dtype": str(t.dtype)} for t in model.outputs],
        "metadata": {},
    }


def inspect_torchscript(path: Path) -> dict[str, Any]:
    """Ultralytics metadata (`config.txt` extra file) of a TorchScript archive when present."""
    import json

    import torch

    extra = {"config.txt": ""}
    torch.jit.load(str(path), map_location="cpu", _extra_files=extra)
    metadata: dict[str, Any] = {}
    classes: list[str] = []
    if extra["config.txt"]:
        try:
            metadata = json.loads(extra["config.txt"])
        except ValueError:
            metadata = {"config.txt": extra["config.txt"][:200]}
        names = metadata.get("names")
        if isinstance(names, dict):
            classes = [str(names[key]) for key in sorted(names, key=int)]
        elif isinstance(names, list):
            classes = [str(n) for n in names]
    return {"inputs": [], "outputs": [], "metadata": {k: str(v) for k, v in metadata.items()}, "classes": classes}


def inspect_ultralytics(path: Path) -> dict[str, Any]:
    """Class names, task and image size of an Ultralytics checkpoint (loads it: runs in rt-torch only)."""
    from ultralytics import YOLO

    model = YOLO(str(path))
    names = model.names
    classes = [str(names[key]) for key in sorted(names)] if isinstance(names, dict) else [str(n) for n in names]
    return {"inputs": [], "outputs": [], "metadata": {"task": str(getattr(model, "task", ""))}, "classes": classes}


INSPECTORS = {
    "onnx": inspect_onnx,
    "tflite": inspect_tflite,
    "tf_savedmodel": inspect_savedmodel,
    "keras": inspect_keras,
    "torchscript": inspect_torchscript,
    "ultralytics_pt": inspect_ultralytics,
}


def inspect_model(fmt: str, path: Path) -> dict[str, Any]:
    """Return facts for a model file.

    Raises:
        ModelLoadError: If the format cannot be inspected or the needed package is missing.
    """
    if fmt not in INSPECTORS:
        raise ModelLoadError(f"inspect is not available for format '{fmt}'")
    try:
        return INSPECTORS[fmt](path)
    except ImportError as error:
        raise ModelLoadError(f"a package needed to inspect '{fmt}' is missing: {error}") from error
