"""JSON-lines IPC server that hosts one model inside a runtime environment.

Started by the worker as `<env python> -m runtimes.host`. It reads requests from stdin, writes responses to
stdout and logs to stderr. One host holds one loaded model. See docs: 05-model-wrappers/IPC-PROTOCOL.md.
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

import cv2
import numpy as np

from runtimes import protocol
from runtimes.datatypes import PredictParams
from runtimes.devices import host_devices
from runtimes.spec import RuntimeSpec
from runtimes.wrappers import get_runner_class
from runtimes.wrappers.base import BaseRunner, RunnerError, UnsupportedOperation, log_to_stderr

PACKAGES = (
    "numpy",
    "opencv-python-headless",
    "onnxruntime",
    "onnxruntime-gpu",
    "torch",
    "torchvision",
    "ultralytics",
    "rfdetr",
    "transformers",
    "tensorflow",
    "keras",
    "ai-edge-litert",
)


def installed_packages() -> dict[str, str]:
    """Versions of the known packages that are installed in this env."""
    found: dict[str, str] = {}
    for name in PACKAGES:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return found


def rss_mb() -> float | None:
    """Resident memory of this process in MB, or `None` when it cannot be read."""
    try:
        import psutil

        return float(round(psutil.Process().memory_info().rss / 1_048_576, 1))
    except ImportError:
        pass
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(peak / (1_048_576 if sys.platform == "darwin" else 1024), 1)
    except ImportError:
        return None


def read_image(path: str) -> np.ndarray:
    """Decode an image with a unicode-safe path (`np.fromfile` + `cv2.imdecode`).

    Raises:
        ValueError: If the file is missing or not an image.
    """
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError as error:
        raise ValueError(f"cannot read image '{path}': {error.strerror}") from error
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"cannot read image '{path}'")
    return image


class Host:
    """The request handler. `serve()` wires it to text streams; tests call `handle()` directly.

    Args:
        runtime: Runtime env name reported by `hello` (`rt-onnx`, ...).
        log: Receives log lines (stderr by default).
        runner_class_for: Resolves a format to a runner class (override in tests).
    """

    def __init__(
        self,
        runtime: str = "unknown",
        log: Callable[[str], None] = log_to_stderr,
        runner_class_for: Callable[[str], type] = get_runner_class,
    ) -> None:
        self.runtime = runtime
        self.log = log
        self._runner_class_for = runner_class_for
        self.runner: BaseRunner | None = None

    def handle(self, request: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """Answer one request.

        Returns:
            `(response, should_exit)`.
        """
        op = request.get("op")
        request_id = request.get("id")
        if op not in protocol.OPS:
            return protocol.error(protocol.BAD_REQUEST, f"unknown op '{op}'", request_id), False
        try:
            handler = getattr(self, f"op_{op}")
            response = handler(request)
        except RunnerError as failure:
            return protocol.error(failure.code, str(failure), request_id, _trace_tail()), False
        except (KeyError, TypeError, ValueError) as failure:
            code = protocol.PREDICT_FAILED if op in ("predict", "predict_batch", "refine") else protocol.BAD_REQUEST
            return protocol.error(code, f"{type(failure).__name__}: {failure}", request_id, _trace_tail()), False
        except Exception as failure:
            code = protocol.LOAD_FAILED if op == "load" else protocol.PREDICT_FAILED
            return protocol.error(code, f"{type(failure).__name__}: {failure}", request_id, _trace_tail()), False
        if request_id is not None:
            response["id"] = request_id
        return response, op == "shutdown"

    def op_hello(self, request: dict[str, Any]) -> dict[str, Any]:
        """Report protocol version, runtime, python, packages and devices."""
        return protocol.ok(
            protocol=protocol.PROTOCOL_VERSION,
            runtime=self.runtime,
            python=platform.python_version(),
            packages=installed_packages(),
            devices=host_devices(),
        )

    def op_load(self, request: dict[str, Any]) -> dict[str, Any]:
        """Load the model of `spec` on `device` and report its info."""
        spec = RuntimeSpec.from_dict(request["spec"])
        device = str(request.get("device", "auto"))
        try:
            runner_class = self._runner_class_for(spec.format)
        except KeyError as error:
            raise UnsupportedOperation(f"unknown model format '{spec.format}'") from error
        if self.runner is not None:
            self.runner.close()
            self.runner = None
        started = time.perf_counter()
        runner = runner_class(spec, device, self.log)
        info = runner.load()
        self.runner = runner
        self.log(
            f"loaded {spec.format} model '{spec.path.name}' on {info.device} in {time.perf_counter() - started:.1f}s"
        )
        if info.fallback:
            self.log(f"device fallback: {info.fallback}")
        return protocol.ok(
            info={
                "classes": info.classes,
                "input_size": info.input_size,
                "device": info.device,
                "warmup_ms": round(info.warmup_ms, 1),
                "rss_mb": rss_mb(),
                "fallback": info.fallback,
                **info.extra,
            }
        )

    def _loaded(self) -> BaseRunner:
        """Return the loaded runner or raise a bad request."""
        if self.runner is None:
            raise ValueError("no model is loaded; send `load` first")
        return self.runner

    def _params(self, raw: dict[str, Any]) -> PredictParams:
        """Parse `params`, mapping class names to ids."""
        runner = self._loaded()
        return PredictParams(
            conf=float(raw.get("conf", 0.25)),
            iou=float(raw.get("iou", 0.7)),
            max_det=int(raw.get("max_det", 300)),
            class_ids=runner.class_ids_for(raw.get("classes")),
        )

    def _predict_one(self, path: str, params: PredictParams) -> dict[str, Any]:
        """Run one image: its decoded size (EXIF rotation applied) and the boxes as protocol dicts."""
        runner = self._loaded()
        image = read_image(path)
        detections = [
            {
                "cls": det.class_id,
                "name": det.name,
                "score": round(det.score, 6),
                "box": [det.x1, det.y1, det.x2, det.y2],
            }
            for det in runner.predict(image, params)
        ]
        return {"width": int(image.shape[1]), "height": int(image.shape[0]), "detections": detections}

    def op_predict(self, request: dict[str, Any]) -> dict[str, Any]:
        """Detect on one image file."""
        started = time.perf_counter()
        params = self._params(request.get("params") or {})
        result = self._predict_one(str(request["image_path"]), params)
        return protocol.ok(**result, ms=round((time.perf_counter() - started) * 1000, 2))

    def op_predict_batch(self, request: dict[str, Any]) -> dict[str, Any]:
        """Detect on several image files; a bad image yields an error entry, not a failed batch."""
        started = time.perf_counter()
        params = self._params(request.get("params") or {})
        results: list[dict[str, Any]] = []
        for path in request["image_paths"]:
            try:
                results.append({"ok": True, **self._predict_one(str(path), params)})
            except (ValueError, RunnerError) as failure:
                results.append({"ok": False, "error": str(failure)})
        return protocol.ok(results=results, ms=round((time.perf_counter() - started) * 1000, 2))

    def op_refine(self, request: dict[str, Any]) -> dict[str, Any]:
        """Tighten boxes on one image (segment-assist runners)."""
        started = time.perf_counter()
        image = read_image(str(request["image_path"]))
        boxes = [[float(v) for v in box] for box in request["boxes"]]
        refined = self._loaded().refine(image, boxes)
        return protocol.ok(boxes=refined, ms=round((time.perf_counter() - started) * 1000, 2))

    def op_set_vocabulary(self, request: dict[str, Any]) -> dict[str, Any]:
        """Set the text prompts of an open-vocabulary runner."""
        self._loaded().set_vocabulary([str(p) for p in request["prompts"]])
        return protocol.ok()

    def op_stats(self, request: dict[str, Any]) -> dict[str, Any]:
        """Memory use of this process."""
        return protocol.ok(rss_mb=rss_mb(), cpu_pct=None)

    def op_inspect(self, request: dict[str, Any]) -> dict[str, Any]:
        """Read facts (inputs, outputs, metadata) from a model file without keeping it loaded."""
        from runtimes.introspect import inspect_model

        return protocol.ok(facts=inspect_model(str(request["format"]), Path(str(request["path"]))))

    def op_export_onnx(self, request: dict[str, Any]) -> dict[str, Any]:
        """Write an ONNX copy of the loaded model (D19)."""
        out = Path(str(request["out_path"]))
        out.mkdir(parents=True, exist_ok=True)
        result = self._loaded().export_onnx(out, request.get("opset"), request.get("imgsz"))
        return protocol.ok(**result)

    def op_shutdown(self, request: dict[str, Any]) -> dict[str, Any]:
        """Release the model; the loop exits after the reply."""
        if self.runner is not None:
            self.runner.close()
            self.runner = None
        return protocol.ok()

    def serve(self, reader: TextIO, writer: TextIO) -> int:
        """Run the request loop until `shutdown` or end of input. Returns the exit code."""
        for line in reader:
            line = line.strip()
            if not line:
                continue
            try:
                request = protocol.decode(line)
            except protocol.ProtocolError as failure:
                writer.write(protocol.encode(protocol.error(protocol.BAD_REQUEST, str(failure))))
                writer.flush()
                continue
            response, should_exit = self.handle(request)
            writer.write(protocol.encode(response))
            writer.flush()
            if should_exit:
                return 0
        if self.runner is not None:
            self.runner.close()
        return 0


def _trace_tail(lines: int = 6) -> str:
    """Last lines of the current traceback (kept short: it travels in a protocol message)."""
    return "".join(traceback.format_exc().splitlines(keepends=True)[-lines:])


def main() -> int:
    """Entry point of `python -m runtimes.host`.

    stdout is reserved for the protocol, so anything a library prints is redirected to stderr.
    """
    # Duplicate the real stdout for the protocol, then point fd 1 at stderr so even C libraries
    # that print (TensorFlow, ONNX Runtime) cannot corrupt the message stream.
    sys.stdout.flush()
    protocol_out = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    sys.stdin.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    host = Host(runtime=os.environ.get("AF_RUNTIME_NAME", "unknown"))
    return host.serve(sys.stdin, protocol_out)


if __name__ == "__main__":
    raise SystemExit(main())
