"""`TorchScriptRunner` (rt-torch): `torch.jit.load` plus a decoder."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from runtimes.datatypes import RunnerInfo
from runtimes.devices import select_torch_device, torch_availability
from runtimes.wrappers.base import ModelLoadError, PredictError, RunnerError, TensorRunner


def flatten_outputs(value: Any) -> list[Any]:
    """Flatten tuple, list and dict model outputs into a list of tensors in declared order."""
    if isinstance(value, dict):
        return [leaf for item in value.values() for leaf in flatten_outputs(item)]
    if isinstance(value, (list, tuple)):
        return [leaf for item in value for leaf in flatten_outputs(item)]
    return [value]


def names_from_config(raw: str) -> list[str]:
    """Class names from the `config.txt` extra file of an Ultralytics TorchScript export (JSON object)."""
    try:
        names = json.loads(raw).get("names")
    except (ValueError, AttributeError):
        return []
    if isinstance(names, dict):
        return [str(names[key]) for key in sorted(names, key=int)]
    return [str(name) for name in names] if isinstance(names, list) else []


class TorchScriptRunner(TensorRunner):
    """Runs TorchScript archives on cpu, mps or cuda."""

    name = "torchscript"
    formats = ("torchscript",)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.model: Any = None
        self.torch: Any = None
        self.device = "cpu"
        self.half = False

    def load(self) -> RunnerInfo:
        """Load the archive, read Ultralytics metadata when present and warm up."""
        try:
            import torch
        except ImportError as error:
            raise ModelLoadError("torch is not installed in this runtime env") from error
        self.torch = torch
        selection = select_torch_device(self.requested_device, *torch_availability())
        self.device, fallback = selection.device, selection.fallback
        try:
            warmup_ms = self._load_on(self.device)
        except RunnerError as error:
            if self.device == "cpu":
                raise
            # Some archives hold tensors a GPU backend cannot take (float64 on MPS): run them on the CPU.
            fallback = f"the model does not run on {self.device}; using cpu ({error})"
            self.device = "cpu"
            warmup_ms = self._load_on(self.device)
        return RunnerInfo(
            classes=self.class_names,
            input_size=list(self.spec.input.size),
            device=self.device,
            warmup_ms=warmup_ms,
            fallback=fallback,
        )

    def _load_on(self, device: str) -> float:
        """Load the archive onto `device` and run one blank image; returns the warm-up time in ms."""
        torch = self.torch
        extra = {"config.txt": ""}
        try:
            self.model = torch.jit.load(str(self.spec.path), map_location=device, _extra_files=extra)
        except Exception as error:
            raise ModelLoadError(f"torch.jit.load failed for '{self.spec.path.name}': {error}") from error
        self.model.eval()
        if not self.class_names:
            self.class_names = names_from_config(extra["config.txt"])
        if not self.class_names:
            raise ModelLoadError("the spec has no classes and the archive carries no class names")
        parameter = next(iter(self.model.parameters()), None)
        self.half = parameter is not None and parameter.dtype == torch.float16
        return self.warmup(self.spec.input.size)

    def forward(self, batch: np.ndarray) -> list[np.ndarray]:
        """Run the module and return every output tensor as float32 numpy."""
        torch = self.torch
        try:
            tensor = torch.from_numpy(batch).to(self.device)
            if self.half:
                tensor = tensor.half()
            with torch.inference_mode():
                result = self.model(tensor)
        except Exception as error:
            raise PredictError(f"TorchScript forward failed: {error}") from error
        return [np.asarray(t.detach().float().cpu().numpy()) for t in flatten_outputs(result)]

    def close(self) -> None:
        """Drop the module."""
        self.model = None
