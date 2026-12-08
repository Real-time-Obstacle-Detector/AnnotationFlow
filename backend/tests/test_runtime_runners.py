"""WR-07..WR-13: runner logic that can be tested without torch, tensorflow or transformers, using stand-in modules.

Real-framework paths (TorchScript, Transformers, RF-DETR, TF) are exercised only when the package is installed;
otherwise they are skipped with a reason.
"""

from __future__ import annotations

import hashlib
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from runtimes.datatypes import PredictParams
from runtimes.spec import RuntimeSpec
from runtimes.wrappers import RUNNERS, get_runner_class
from runtimes.wrappers.adapter_runner import AdapterRunner
from runtimes.wrappers.base import ModelLoadError, PredictError
from runtimes.wrappers.tf_runners import TFLiteRunner, dequantize, quantize
from runtimes.wrappers.torchscript_runner import flatten_outputs, names_from_config
from runtimes.wrappers.ultralytics_runner import UltralyticsRunner

ADAPTER_SOURCE = """
import numpy as np

def build(weights_path, device):
    return {"weights": str(weights_path), "device": device}

def classes():
    return ["cat", "dog"]

def predict(model, image_bgr, conf):
    h, w = image_bgr.shape[:2]
    return [
        (0.0, 0.0, w / 2, h / 2, 0.9, 0),
        (1.0, 1.0, w / 2 + 1, h / 2 + 1, 0.8, 0),   # overlaps the first box: removed by NMS
        (w / 2, h / 2, float(w), float(h), 0.7, 1),
        (0.0, 0.0, 5.0, 5.0, 0.1, 1),                # below conf
    ]
"""


def sha(path: Path) -> str:
    """SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def adapter_spec(tmp_path: Path, source: str = ADAPTER_SOURCE, pinned: str | None = None) -> RuntimeSpec:
    """Write `adapter.py` and a fake weights file and build the runtime spec."""
    adapter = tmp_path / "adapter.py"
    adapter.write_text(source)
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"w")
    return RuntimeSpec.from_dict(
        {
            "format": "torch_adapter",
            "path": str(weights),
            "classes": None,
            "adapter": {"path": str(adapter), "sha256": pinned if pinned is not None else sha(adapter)},
        }
    )


def test_every_runner_class_is_importable_lazily() -> None:
    assert set(RUNNERS) >= {
        "onnx",
        "torchscript",
        "ultralytics_pt",
        "torch_adapter",
        "rfdetr",
        "hf_detector",
        "tf_savedmodel",
        "keras",
        "tflite",
    }
    for fmt in RUNNERS:
        assert get_runner_class(fmt).formats[0] == fmt


def test_adapter_runner_loads_pinned_adapter_and_applies_nms(tmp_path: Path) -> None:
    runner = AdapterRunner(adapter_spec(tmp_path), "cpu", lambda _m: None)
    info = runner.load()
    assert info.classes == ["cat", "dog"] and info.device == "cpu"
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    found = runner.predict(image, PredictParams(conf=0.3, iou=0.5))
    assert [(d.name, d.score) for d in found] == [("cat", pytest.approx(0.9)), ("dog", pytest.approx(0.7))]
    assert runner.predict(image, PredictParams(conf=0.3, class_ids=(1,)))[0].name == "dog"
    assert runner.predict(image, PredictParams(conf=0.99)) == []


def test_adapter_runner_refuses_a_modified_file(tmp_path: Path) -> None:
    spec = adapter_spec(tmp_path, pinned="0" * 64)
    with pytest.raises(ModelLoadError, match="adapter_not_trusted"):
        AdapterRunner(spec, "cpu", lambda _m: None).load()
    spec = adapter_spec(tmp_path)
    assert spec.adapter_path is not None
    spec.adapter_path.write_text(ADAPTER_SOURCE + "\n# tampered\n")
    with pytest.raises(ModelLoadError, match="adapter_not_trusted"):
        AdapterRunner(spec, "cpu", lambda _m: None).load()


def test_adapter_runner_reports_missing_packages_and_functions(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError, match="adapter_dependency_missing: some_package_that_is_not_installed"):
        AdapterRunner(
            adapter_spec(tmp_path, "import some_package_that_is_not_installed\n"), "cpu", lambda _m: None
        ).load()
    with pytest.raises(ModelLoadError, match="must define build, classes, predict"):
        AdapterRunner(adapter_spec(tmp_path, "x = 1\n"), "cpu", lambda _m: None).load()


def test_adapter_predict_errors_become_predict_errors(tmp_path: Path) -> None:
    source = ADAPTER_SOURCE.replace("h, w = image_bgr.shape[:2]", "raise RuntimeError('bad weights')")
    runner = AdapterRunner(adapter_spec(tmp_path, source), "cpu", lambda _m: None)
    runner.load()
    with pytest.raises(PredictError, match="bad weights"):
        runner.predict(np.zeros((10, 10, 3), dtype=np.uint8), PredictParams())


class FakeArray:
    """Stands in for a torch tensor: `.cpu().numpy()`."""

    def __init__(self, data: Any) -> None:
        self.data = np.asarray(data)

    def cpu(self) -> FakeArray:
        return self

    def numpy(self) -> np.ndarray:
        return self.data


def test_ultralytics_runner_converts_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    class FakeYOLO:
        names = {0: "person", 1: "stairs"}

        def __init__(self, path: str) -> None:
            self.path = path

        def predict(self, image: np.ndarray, **kwargs: Any) -> list[Any]:
            calls.append(kwargs)
            boxes = types.SimpleNamespace(
                xyxy=FakeArray([[1, 2, 30, 40], [5, 5, 9, 9]]), conf=FakeArray([0.8, 0.5]), cls=FakeArray([1.0, 0.0])
            )
            return [types.SimpleNamespace(boxes=boxes)]

    settings = types.SimpleNamespace(update=lambda _values: None)
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO, settings=settings))
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"x")
    runner = UltralyticsRunner(
        RuntimeSpec.from_dict({"format": "ultralytics_pt", "path": str(weights), "classes": None}),
        "cpu",
        lambda _m: None,
    )
    info = runner.load()
    assert info.classes == ["person", "stairs"]
    found = runner.predict(
        np.zeros((50, 50, 3), dtype=np.uint8), PredictParams(conf=0.4, iou=0.6, max_det=5, class_ids=(0, 1))
    )
    assert [(d.name, d.class_id) for d in found] == [("stairs", 1), ("person", 0)]
    assert calls[-1]["classes"] == [0, 1] and calls[-1]["conf"] == 0.4 and calls[-1]["verbose"] is False
    assert runner.predict(np.zeros((8, 8, 3), dtype=np.uint8), PredictParams(class_ids=())) == []


def test_ultralytics_runner_explains_a_missing_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    spec = RuntimeSpec.from_dict({"format": "ultralytics_pt", "path": str(tmp_path / "x.pt"), "classes": ["a"]})
    with pytest.raises(ModelLoadError, match="ultralytics is not installed"):
        UltralyticsRunner(spec, "cpu", lambda _m: None).load()


def test_rfdetr_runner_passes_the_selected_device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from runtimes.wrappers import rfdetr_runner

    built: dict[str, Any] = {}

    def nano(**kwargs: Any) -> Any:
        built.update(kwargs)
        return types.SimpleNamespace()

    monkeypatch.setitem(sys.modules, "rfdetr", types.SimpleNamespace(RFDETRNano=nano))
    monkeypatch.setattr(rfdetr_runner, "torch_availability", lambda: (False, True))
    monkeypatch.setattr(rfdetr_runner.RFDETRRunner, "warmup", lambda self, size: 1.0)
    spec = RuntimeSpec.from_dict(
        {"format": "rfdetr", "path": str(tmp_path / "w.pth"), "classes": ["a"], "extra": {"variant": "nano"}}
    )
    info = rfdetr_runner.RFDETRRunner(spec, "auto", lambda _line: None).load()
    assert info.device == "mps" and built["device"] == "mps" and built["num_classes"] == 1


def test_rfdetr_runner_maps_coco_ids_through_the_library_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from runtimes.wrappers import rfdetr_runner

    found = types.SimpleNamespace(
        class_id=np.array([1, 32]),
        confidence=np.array([0.9, 0.8]),
        xyxy=np.array([[0, 0, 10, 10], [1, 1, 5, 5]], np.float32),
        data={"class_name": np.array(["person", "tie"])},
    )
    model = types.SimpleNamespace(class_names=["person", "bicycle", "tie"], predict=lambda image, threshold: found)
    monkeypatch.setitem(sys.modules, "rfdetr", types.SimpleNamespace(RFDETRNano=lambda **kwargs: model))
    monkeypatch.setattr(rfdetr_runner.RFDETRRunner, "warmup", lambda self, size: 1.0)
    spec = RuntimeSpec.from_dict({"format": "rfdetr", "path": str(tmp_path / "w.pth"), "extra": {"variant": "nano"}})
    runner = rfdetr_runner.RFDETRRunner(spec, "cpu", lambda _line: None)
    runner.load()
    blank = np.zeros((20, 20, 3), np.uint8)
    assert [(d.name, d.class_id) for d in runner.predict(blank, PredictParams())] == [("person", 0), ("tie", 2)]
    only = PredictParams(class_ids=runner.class_ids_for(["tie"]))
    assert [d.name for d in runner.predict(blank, only)] == ["tie"]


def test_quantization_helpers_round_trip() -> None:
    values = np.array([0.0, 100 / 255, 1.0], dtype=np.float32)
    packed = quantize(values, 1 / 255, -128, np.int8)
    assert packed.dtype == np.int8 and packed.tolist() == [-128, -28, 127]
    assert dequantize(packed, 1 / 255, -128) == pytest.approx([0.0, 100 / 255, 1.0], abs=0.005)
    assert quantize(np.array([10.0]), 0.001, 0, np.int8).tolist() == [127]  # saturates


class FakeInterpreter:
    """A TFLite interpreter with an int8 input and an int8 output holding one normalised yolo_v8 box."""

    last_input: np.ndarray | None = None

    def __init__(self, model_path: str, num_threads: int = 1) -> None:
        self.tensors: dict[int, np.ndarray] = {}

    def allocate_tensors(self) -> None:
        return None

    def get_input_details(self) -> list[dict[str, Any]]:
        return [
            {
                "index": 0,
                "name": "in",
                "shape": np.array([1, 64, 64, 3]),
                "dtype": np.int8,
                "quantization": (1 / 255, -128),
            }
        ]

    def get_output_details(self) -> list[dict[str, Any]]:
        return [
            {"index": 1, "name": "out", "shape": np.array([1, 6, 4]), "dtype": np.int8, "quantization": (1 / 255, -128)}
        ]

    def set_tensor(self, index: int, value: np.ndarray) -> None:
        type(self).last_input = value

    def invoke(self) -> None:
        real = np.zeros((1, 6, 4), dtype=np.float32)
        real[0, :, 0] = [0.5, 0.5, 0.25, 0.125, 0.9, 0.05]  # cx, cy, w, h, two class scores (normalised)
        self.tensors[1] = quantize(real, 1 / 255, -128, np.int8)

    def get_tensor(self, index: int) -> np.ndarray:
        return self.tensors[index]


def test_tflite_runner_quantises_input_and_dequantises_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package = types.ModuleType("ai_edge_litert")
    module = types.ModuleType("ai_edge_litert.interpreter")
    module.Interpreter = FakeInterpreter  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ai_edge_litert", package)
    monkeypatch.setitem(sys.modules, "ai_edge_litert.interpreter", module)
    model = tmp_path / "m.tflite"
    model.write_bytes(b"x")
    spec = RuntimeSpec.from_dict(
        {
            "format": "tflite",
            "path": str(model),
            "classes": ["a", "b"],
            "output": {"layout": "yolo_v8", "normalized_boxes": True},
        }
    )
    runner = TFLiteRunner(spec, "cpu", lambda _m: None)
    info = runner.load()
    assert info.input_size == [64, 64] and info.extra["quantized_input"] is True
    image = np.full((64, 64, 3), 200, dtype=np.uint8)
    found = runner.predict(image, PredictParams(conf=0.5, iou=0.5))
    assert FakeInterpreter.last_input is not None
    assert FakeInterpreter.last_input.dtype == np.int8 and FakeInterpreter.last_input.shape == (1, 64, 64, 3)
    assert int(FakeInterpreter.last_input[0, 0, 0, 0]) == 200 - 128
    assert len(found) == 1 and found[0].name == "a"
    assert (found[0].x1, found[0].y1, found[0].x2, found[0].y2) == pytest.approx((24, 28, 40, 36), abs=0.5)


def test_tf_runners_require_class_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("ai_edge_litert.interpreter")
    module.Interpreter = FakeInterpreter  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ai_edge_litert", types.ModuleType("ai_edge_litert"))
    monkeypatch.setitem(sys.modules, "ai_edge_litert.interpreter", module)
    spec = RuntimeSpec.from_dict({"format": "tflite", "path": str(tmp_path / "m.tflite"), "classes": None})
    with pytest.raises(ModelLoadError, match="class names"):
        TFLiteRunner(spec, "cpu", lambda _m: None).load()


def test_torchscript_helpers() -> None:
    assert flatten_outputs(({"a": [1, 2], "b": 3}, 4)) == [1, 2, 3, 4]
    assert names_from_config('{"names": {"1": "b", "0": "a"}}') == ["a", "b"]
    assert names_from_config("not json") == []


def test_torchscript_falls_back_to_cpu_when_the_gpu_cannot_load_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from runtimes.wrappers import torchscript_runner

    def load(path: str, map_location: str, _extra_files: dict[str, str]) -> Any:
        if map_location == "mps":
            raise RuntimeError("MPS has no float64")
        return types.SimpleNamespace(eval=lambda: None, parameters=lambda: iter(()))

    monkeypatch.setitem(
        sys.modules, "torch", types.SimpleNamespace(jit=types.SimpleNamespace(load=load), float16="f16")
    )
    monkeypatch.setattr(torchscript_runner, "torch_availability", lambda: (False, True))
    monkeypatch.setattr(torchscript_runner.TorchScriptRunner, "warmup", lambda self, size: 1.0)
    spec = RuntimeSpec.from_dict({"format": "torchscript", "path": str(tmp_path / "m.ts"), "classes": ["a"]})
    info = torchscript_runner.TorchScriptRunner(spec, "auto", lambda _line: None).load()
    assert info.device == "cpu" and info.fallback and "float64" in info.fallback


def test_torchscript_runner_with_real_torch(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch", reason="torch is not installed in the test env")
    from runtimes.wrappers.torchscript_runner import TorchScriptRunner

    class Tiny(torch.nn.Module):  # type: ignore[misc]
        def forward(self, x: Any) -> Any:
            out = torch.zeros((1, 6, 4))
            out[0, :, 0] = torch.tensor([32.0, 32.0, 16.0, 8.0, 0.9, 0.1]) + 0 * x.sum()
            return out

    path = tmp_path / "tiny.torchscript"
    torch.jit.script(Tiny()).save(str(path))
    spec = RuntimeSpec.from_dict(
        {"format": "torchscript", "path": str(path), "classes": ["a", "b"], "input": {"size": [64, 64]}}
    )
    runner = TorchScriptRunner(spec, "cpu", lambda _m: None)
    runner.load()
    found = runner.predict(np.zeros((64, 64, 3), dtype=np.uint8), PredictParams(conf=0.5))
    assert len(found) == 1 and found[0].name == "a"
