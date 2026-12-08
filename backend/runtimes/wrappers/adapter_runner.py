"""`AdapterRunner` (rt-torch): runs raw PyTorch weights through a user-supplied `adapter.py` (D21, contract v1).

The adapter is arbitrary code. It is imported only here, inside the host, and only when its sha256 equals
the value the user confirmed in the trust dialog. See docs: 05-model-wrappers/runtimes/adapter.md.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from runtimes.datatypes import PredictParams, RawDetection, RunnerInfo
from runtimes.devices import select_torch_device, torch_availability
from runtimes.wrappers.base import FrameworkRunner, ModelLoadError, PredictError
from runtimes.wrappers.decoders.nms import class_wise_nms

REQUIRED_FUNCTIONS = ("build", "classes", "predict")


def file_sha256(path: Path) -> str:
    """SHA-256 of a file, streamed."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class AdapterRunner(FrameworkRunner):
    """Calls `build`, `classes` and `predict` of the adapter module."""

    name = "adapter"
    formats = ("torch_adapter",)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.module: ModuleType | None = None
        self.model: Any = None

    def _import_adapter(self) -> ModuleType:
        """Verify the pinned hash, then import `adapter.py` from its path."""
        path = self.spec.adapter_path
        if path is None or not path.is_file():
            raise ModelLoadError("adapter.py is missing")
        if not self.spec.adapter_sha256 or file_sha256(path) != self.spec.adapter_sha256:
            raise ModelLoadError("adapter_not_trusted: adapter.py differs from the version you confirmed")
        module_spec = importlib.util.spec_from_file_location("annotationflow_adapter", path)
        if module_spec is None or module_spec.loader is None:
            raise ModelLoadError("adapter.py cannot be imported")
        module = importlib.util.module_from_spec(module_spec)
        try:
            module_spec.loader.exec_module(module)
        except ModuleNotFoundError as error:
            raise ModelLoadError(f"adapter_dependency_missing: {error.name}") from error
        except Exception as error:
            raise ModelLoadError(f"adapter.py failed to import: {type(error).__name__}: {error}") from error
        missing = [name for name in REQUIRED_FUNCTIONS if not callable(getattr(module, name, None))]
        if missing:
            raise ModelLoadError(f"adapter.py must define {', '.join(missing)}")
        return module

    def load(self) -> RunnerInfo:
        """Import the adapter, build the model on the selected device and read the class names."""
        self.module = self._import_adapter()
        selection = select_torch_device(self.requested_device, *torch_availability())
        try:
            self.model = self.module.build(self.spec.path, selection.device)
            names = [str(name) for name in self.module.classes()]
        except Exception as error:
            raise ModelLoadError(f"adapter.build failed: {type(error).__name__}: {error}") from error
        self.class_names = names or self.class_names
        return RunnerInfo(
            classes=self.class_names, input_size=[0, 0], device=selection.device, fallback=selection.fallback
        )

    def predict(self, image: np.ndarray, params: PredictParams) -> list[RawDetection]:
        """Call `adapter.predict`, filter classes and apply class-wise NMS (the adapter contract leaves NMS to us)."""
        assert self.module is not None
        try:
            rows = list(self.module.predict(self.model, image, params.conf))
        except Exception as error:
            raise PredictError(f"adapter.predict failed: {type(error).__name__}: {error}") from error
        rows = [row for row in rows if row[4] >= params.conf]
        if params.class_ids is not None:
            rows = [row for row in rows if int(row[5]) in params.class_ids]
        if not rows:
            return []
        boxes = np.asarray([row[:4] for row in rows], dtype=np.float32)
        scores = np.asarray([row[4] for row in rows], dtype=np.float32)
        class_ids = np.asarray([int(row[5]) for row in rows], dtype=np.int64)
        keep = class_wise_nms(boxes, scores, class_ids, params.iou, params.max_det)
        return self.to_raw_boxes(boxes[keep], scores[keep], class_ids[keep])

    def close(self) -> None:
        """Drop the model and the module."""
        self.model = None
        self.module = None
