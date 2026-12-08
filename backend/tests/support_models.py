"""Fixtures that build tiny real models for tests: an ONNX file with a yolo_v8-shaped output (needs `onnx`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Two boxes in 64x64 model-input pixels: (cx, cy, w, h, class scores).
V8_ROWS = [
    (32.0, 32.0, 16.0, 8.0, (0.9, 0.05)),  # class 0
    (16.0, 40.0, 10.0, 10.0, (0.1, 0.8)),  # class 1
]
ANCHORS = 16


def v8_constant(nc: int = 2) -> np.ndarray:
    """The constant `(1, 4+nc, ANCHORS)` tensor the tiny model always returns; unused anchors score 0."""
    tensor = np.zeros((1, 4 + nc, ANCHORS), dtype=np.float32)
    for index, (cx, cy, w, h, scores) in enumerate(V8_ROWS):
        tensor[0, :4, index] = (cx, cy, w, h)
        tensor[0, 4 : 4 + nc, index] = scores[:nc]
    return tensor


def build_yolo_v8_onnx(path: Path, nc: int = 2, size: int = 64, names: dict[int, str] | None = None) -> Path:
    """Write an ONNX model: input `images (1,3,size,size)`, output `output0` = constant + 0 * sum(images).

    The model carries Ultralytics-style metadata (`names`, `imgsz`, `stride`) so inspection can read it.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    constant = numpy_helper.from_array(v8_constant(nc), name="const")
    zero = numpy_helper.from_array(np.zeros((), dtype=np.float32), name="zero")
    nodes = [
        helper.make_node("ReduceSum", ["images"], ["total"], keepdims=0),
        helper.make_node("Mul", ["total", "zero"], ["nothing"]),
        helper.make_node("Add", ["const", "nothing"], ["output0"]),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny_yolo",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 4 + nc, ANCHORS])],
        initializer=[constant, zero],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    labels = names or {0: "person", 1: "stairs"}
    for key, value in {"names": str(labels), "imgsz": f"[{size}, {size}]", "stride": "32"}.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path
