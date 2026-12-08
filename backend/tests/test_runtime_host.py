"""WR-02, WR-06, WR-17: IPC protocol, the host loop with a dummy runner, devices, preprocessing and the ONNX runner."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from runtimes import devices, protocol
from runtimes.datatypes import PredictParams
from runtimes.devices import select_onnx_providers, select_tf_device, select_torch_device
from runtimes.host import Host
from runtimes.spec import InputConfig, RuntimeSpec
from runtimes.wrappers.onnx_runner import OnnxRunner, parse_ultralytics_names
from runtimes.wrappers.preprocess import letterbox, prepare
from tests.support_models import build_yolo_v8_onnx

BACKEND = Path(__file__).resolve().parents[1]


def write_image(path: Path, width: int = 128, height: int = 64) -> Path:
    """Write a noisy BGR image (a flat colour would be a useless test input)."""
    rng = np.random.default_rng(1)
    cv2.imwrite(str(path), rng.integers(0, 255, (height, width, 3), dtype=np.uint8))
    return path


def test_protocol_round_trip_and_errors() -> None:
    line = protocol.encode({"op": "hello", "protocol": 1, "text": "café"})
    assert line.endswith("\n") and "\n" not in line[:-1]
    assert protocol.decode(line)["text"] == "café"
    with pytest.raises(protocol.ProtocolError, match="invalid JSON"):
        protocol.decode("{nope")
    with pytest.raises(protocol.ProtocolError, match="object"):
        protocol.decode("[1]")
    failure = protocol.error(protocol.PREDICT_FAILED, "x", request_id=7)
    assert failure["ok"] is False and failure["id"] == 7 and failure["error"]["code"] == "predict_failed"


def test_host_dummy_lifecycle_in_process(tmp_path: Path) -> None:
    host = Host(runtime="rt-test", log=lambda _m: None)
    hello, _ = host.handle({"op": "hello", "protocol": 1})
    assert hello["ok"] and hello["protocol"] == protocol.PROTOCOL_VERSION and hello["runtime"] == "rt-test"
    assert "cpu" in hello["devices"] and "numpy" in hello["packages"]

    early, _ = host.handle({"op": "predict", "id": "p0", "image_path": "x.png"})
    assert early["error"]["code"] == "predict_failed" or early["error"]["code"] == "bad_request"

    spec = {"format": "dummy", "path": str(tmp_path / "model.bin"), "classes": ["car", "bus"]}
    loaded, _ = host.handle({"op": "load", "spec": spec, "device": "auto"})
    assert loaded["ok"] and loaded["info"]["classes"] == ["car", "bus"]

    image = write_image(tmp_path / "a.png")
    reply, _ = host.handle({"op": "predict", "id": "p1", "image_path": str(image), "params": {"conf": 0.3}})
    assert reply["ok"] and reply["id"] == "p1"
    assert reply["detections"][0]["name"] == "car" and reply["detections"][0]["box"] == [32.0, 16.0, 96.0, 48.0]

    batch, _ = host.handle(
        {"op": "predict_batch", "id": "b", "image_paths": [str(image), str(tmp_path / "missing.png")]}
    )
    assert batch["results"][0]["ok"] and not batch["results"][1]["ok"]

    vocab, _ = host.handle({"op": "set_vocabulary", "prompts": ["a"]})
    assert vocab["error"]["code"] == "unsupported_format"
    unknown, _ = host.handle({"op": "nope"})
    assert unknown["error"]["code"] == "bad_request"
    bye, should_exit = host.handle({"op": "shutdown"})
    assert bye["ok"] and should_exit


def test_host_reports_unreadable_images_and_unknown_formats(tmp_path: Path) -> None:
    host = Host(log=lambda _m: None)
    host.handle({"op": "load", "spec": {"format": "dummy", "path": str(tmp_path / "m.bin"), "classes": ["a"]}})
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")
    reply, _ = host.handle({"op": "predict", "id": 1, "image_path": str(broken)})
    assert reply["error"]["code"] == "predict_failed" and "cannot read image" in reply["error"]["message"]
    missing_format, _ = host.handle({"op": "load", "spec": {"format": "mystery", "path": "x"}})
    assert missing_format["error"]["code"] == "unsupported_format"


def test_host_serves_over_real_pipes(tmp_path: Path) -> None:
    """Spawn `python -m runtimes.host`: stdout carries only protocol lines, logs go to stderr."""
    image = write_image(tmp_path / "a.png")
    requests = [
        {"op": "hello", "protocol": 1},
        {"op": "load", "spec": {"format": "dummy", "path": str(tmp_path / "m.bin"), "classes": ["x"]}, "device": "cpu"},
        {"op": "predict", "id": 1, "image_path": str(image), "params": {}},
        {"op": "shutdown"},
    ]
    result = subprocess.run(
        [sys.executable, "-m", "runtimes.host"],
        input="".join(protocol.encode(r) for r in requests),
        capture_output=True,
        text=True,
        cwd=BACKEND,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0
    replies = [json.loads(line) for line in result.stdout.splitlines()]
    assert [r["ok"] for r in replies] == [True, True, True, True]
    assert "loaded dummy model" in result.stderr


def test_host_rejects_garbage_lines() -> None:
    out = io.StringIO()
    Host(log=lambda _m: None).serve(io.StringIO("garbage\n\n" + protocol.encode({"op": "shutdown"})), out)
    first, second = (json.loads(line) for line in out.getvalue().splitlines())
    assert first["error"]["code"] == "bad_request" and second["ok"]


def test_device_selection_auto_orders() -> None:
    assert select_torch_device("auto", cuda=True, mps=True).device == "cuda"
    assert select_torch_device("auto", cuda=False, mps=True).device == "mps"
    assert select_torch_device("auto", cuda=False, mps=False).device == "cpu"
    fallback = select_torch_device("cuda", cuda=False, mps=True)
    assert fallback.device == "cpu" and fallback.fallback and "cuda" in fallback.fallback
    assert select_torch_device("cuda:1", cuda=True, mps=False).device == "cuda:1"

    every = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"]
    assert select_onnx_providers("auto", every).providers == ("CUDAExecutionProvider", "CPUExecutionProvider")
    trt = select_onnx_providers("auto", every, tensorrt_enabled=True)
    assert trt.providers == ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
    mac = select_onnx_providers("auto", ["CoreMLExecutionProvider", "CPUExecutionProvider"])
    assert mac.device == "coreml" and mac.providers[0] == "CoreMLExecutionProvider"
    assert select_onnx_providers("cpu", every).providers == ("CPUExecutionProvider",)
    missing = select_onnx_providers("cuda", ["CPUExecutionProvider"])
    assert missing.device == "cpu" and missing.fallback is not None
    assert select_onnx_providers("mps", ["CoreMLExecutionProvider", "CPUExecutionProvider"]).device == "coreml"

    assert select_tf_device("auto", gpu_visible=True).device == "cuda"
    assert select_tf_device("auto", gpu_visible=False).device == "cpu"
    assert select_tf_device("mps", gpu_visible=False).fallback is not None


def test_host_devices_name_the_onnx_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    providers = ["CUDAExecutionProvider", "CoreMLExecutionProvider", "AzureExecutionProvider", "CPUExecutionProvider"]
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(get_available_providers=lambda: providers))
    monkeypatch.setattr(devices, "has_module", lambda name: name == "onnxruntime")
    assert devices.host_devices() == ["cpu", "cuda", "coreml"]


def test_letterbox_numbers_and_prepare_layouts() -> None:
    image = np.full((64, 128, 3), 200, dtype=np.uint8)
    padded, meta = letterbox(image, 64, 64, 114)
    assert padded.shape == (64, 64, 3)
    assert (meta.scale_x, meta.pad_x, meta.pad_y) == (0.5, 0.0, 16.0)
    assert padded[0, 0, 0] == 114 and padded[32, 32, 0] == 200

    batch, _ = prepare(image, InputConfig(size=(64, 64)))
    assert batch.shape == (1, 3, 64, 64) and batch.dtype == np.float32 and batch.max() == pytest.approx(200 / 255)
    nhwc, _ = prepare(image, InputConfig(size=(32, 32), layout="nhwc", resize="stretch"))
    assert nhwc.shape == (1, 32, 32, 3)
    raw, _ = prepare(image, InputConfig(size=(64, 64), dtype="uint8"))
    assert raw.dtype == np.uint8 and raw.max() == 200
    bgr_first, _ = prepare(
        np.dstack([np.full((8, 8), v, np.uint8) for v in (10, 20, 30)]),
        InputConfig(size=(8, 8), color="bgr", scale=1.0),
    )
    assert bgr_first[0, :, 0, 0].tolist() == [10.0, 20.0, 30.0]
    rgb_first, _ = prepare(
        np.dstack([np.full((8, 8), v, np.uint8) for v in (10, 20, 30)]),
        InputConfig(size=(8, 8), color="rgb", scale=1.0),
    )
    assert rgb_first[0, :, 0, 0].tolist() == [30.0, 20.0, 10.0]


def test_parse_ultralytics_names() -> None:
    assert parse_ultralytics_names("{0: 'a', 2: 'c', 1: 'b'}") == ["a", "b", "c"]
    assert parse_ultralytics_names("['x', 'y']") == ["x", "y"]
    assert parse_ultralytics_names("nonsense(") == []


def onnx_spec(model: Path, **overrides: Any) -> RuntimeSpec:
    """A runtime spec for the tiny model with the documented yolo_v8 defaults."""
    data: dict[str, Any] = {
        "format": "onnx",
        "path": str(model),
        "classes": ["person", "stairs"],
        "input": {"size": [64, 64]},
        "output": {"layout": "yolo_v8"},
    }
    data.update(overrides)
    return RuntimeSpec.from_dict(data)


def test_onnx_runner_end_to_end(tmp_path: Path) -> None:
    model = build_yolo_v8_onnx(tmp_path / "tiny.onnx")
    runner = OnnxRunner(onnx_spec(model), "cpu", lambda _m: None)
    info = runner.load()
    assert info.device == "cpu" and info.classes == ["person", "stairs"]

    image = cv2.imread(str(write_image(tmp_path / "scene.png")))  # 128 x 64
    detections = runner.predict(image, PredictParams(conf=0.25, iou=0.5))
    assert [d.name for d in detections] == ["person", "stairs"]
    first = detections[0]
    # (32, 32, 16, 8) in input px, scale 0.5, pad_y 16 -> x 48..80, y 24..40
    assert (first.x1, first.y1, first.x2, first.y2) == pytest.approx((48, 24, 80, 40))
    assert first.score == pytest.approx(0.9)
    only_stairs = runner.predict(image, PredictParams(class_ids=runner.class_ids_for(["stairs"])))
    assert [d.name for d in only_stairs] == ["stairs"]
    assert runner.predict(image, PredictParams(conf=0.95)) == []


def test_onnx_runner_reads_classes_and_size_from_metadata(tmp_path: Path) -> None:
    model = build_yolo_v8_onnx(tmp_path / "tiny.onnx", names={0: "bike", 1: "bus"})
    spec = RuntimeSpec.from_dict({"format": "onnx", "path": str(model), "classes": [], "output": {"layout": "yolo_v8"}})
    runner = OnnxRunner(spec, "cpu", lambda _m: None)
    info = runner.load()
    assert info.classes == ["bike", "bus"] and info.input_size == [64, 64]


def test_onnx_runner_errors(tmp_path: Path) -> None:
    from runtimes.wrappers.base import ModelLoadError

    broken = tmp_path / "broken.onnx"
    broken.write_bytes(b"this is not onnx")
    with pytest.raises(ModelLoadError, match="could not load"):
        OnnxRunner(onnx_spec(broken), "cpu", lambda _m: None).load()


def test_host_inspects_onnx_and_runs_it(tmp_path: Path) -> None:
    model = build_yolo_v8_onnx(tmp_path / "tiny.onnx")
    host = Host(log=lambda _m: None)
    facts, _ = host.handle({"op": "inspect", "format": "onnx", "path": str(model)})
    assert facts["facts"]["inputs"][0]["shape"] == [1, 3, 64, 64]
    assert facts["facts"]["outputs"][0]["shape"] == [1, 6, 16]
    assert facts["facts"]["classes"] == ["person", "stairs"]
    spec = {"format": "onnx", "path": str(model), "classes": ["person", "stairs"], "output": {"layout": "yolo_v8"}}
    loaded, _ = host.handle({"op": "load", "spec": spec, "device": "cpu"})
    assert loaded["ok"] and loaded["info"]["input_size"] == [64, 64]
    image = write_image(tmp_path / "scene.png")
    reply, _ = host.handle({"op": "predict", "id": 1, "image_path": str(image), "params": {"classes": ["stairs"]}})
    assert [d["name"] for d in reply["detections"]] == ["stairs"]
