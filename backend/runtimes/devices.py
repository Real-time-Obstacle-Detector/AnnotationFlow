"""Device auto-selection per runtime (D9, ARCHITECTURE section 4). Pure functions with injectable availability.

`device="auto"` resolves per runtime: torch CUDA, MPS, CPU; ONNX Runtime TensorRT (opt-in), CUDA, CoreML, CPU;
TensorFlow GPU if visible, else CPU. An explicit device that is not available falls back to CPU and says why,
so the worker can write a `#runtime` log line.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass

ONNX_PROVIDER_BY_DEVICE = {
    "tensorrt": "TensorrtExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "mps": "CoreMLExecutionProvider",
    "cpu": "CPUExecutionProvider",
}
ONNX_DEVICE_BY_PROVIDER = {
    "TensorrtExecutionProvider": "tensorrt",
    "CUDAExecutionProvider": "cuda",
    "CoreMLExecutionProvider": "coreml",
    "CPUExecutionProvider": "cpu",
}


@dataclass(frozen=True)
class Selection:
    """Result of device selection.

    Attributes:
        device: Device label (`cpu`, `cuda`, `mps`, `coreml`, `tensorrt`).
        providers: ONNX Runtime providers in order (empty for other runtimes).
        fallback: Why the requested device was not used, or `None`.
    """

    device: str
    providers: tuple[str, ...] = ()
    fallback: str | None = None


def select_torch_device(requested: str, cuda: bool, mps: bool) -> Selection:
    """Pick a torch device from availability flags.

    Args:
        requested: `auto`, `cpu`, `cuda`, `mps` (also `cuda:0` style names).
        cuda: Whether `torch.cuda.is_available()`.
        mps: Whether `torch.backends.mps.is_available()`.
    """
    wanted = requested.split(":")[0]
    if wanted == "auto":
        return Selection("cuda" if cuda else "mps" if mps else "cpu")
    if wanted == "cpu":
        return Selection("cpu")
    available = {"cuda": cuda, "mps": mps}
    if available.get(wanted):
        return Selection(requested)
    return Selection("cpu", fallback=f"device '{requested}' is not available here; using cpu")


def select_onnx_providers(requested: str, available: list[str], tensorrt_enabled: bool = False) -> Selection:
    """Pick ONNX Runtime providers: requested/auto order intersected with `available`, CPU always last.

    TensorRT takes part in `auto` only when `tensorrt_enabled` (its first run builds an engine, which is slow).
    """

    def present(device: str) -> bool:
        return ONNX_PROVIDER_BY_DEVICE[device] in available

    if requested == "auto":
        order = [d for d in ("tensorrt", "cuda", "coreml") if present(d) and (d != "tensorrt" or tensorrt_enabled)]
        chain = order[:1]
        fallback = None
    elif requested == "cpu":
        chain, fallback = [], None
    elif requested in ONNX_PROVIDER_BY_DEVICE and present(requested):
        chain, fallback = [requested], None
    else:
        chain, fallback = [], f"device '{requested}' is not available here; using cpu"
    if chain == ["tensorrt"] and present("cuda"):
        chain.append("cuda")  # TensorRT falls back to CUDA, then CPU
    providers = tuple(ONNX_PROVIDER_BY_DEVICE[d] for d in chain) + ("CPUExecutionProvider",)
    label = "coreml" if chain == ["mps"] else (chain[0] if chain else "cpu")
    return Selection(label, providers, fallback)


def select_tf_device(requested: str, gpu_visible: bool) -> Selection:
    """Pick TensorFlow's device: a visible GPU for `auto`/`cuda`, else CPU (TFLite always runs on CPU)."""
    if requested in ("auto", "cuda") and gpu_visible:
        return Selection("cuda")
    if requested in ("auto", "cpu"):
        return Selection("cpu")
    return Selection("cpu", fallback=f"device '{requested}' is not available here; using cpu")


def has_module(name: str) -> bool:
    """Whether a package is importable (without importing it)."""
    return importlib.util.find_spec(name) is not None


def torch_availability() -> tuple[bool, bool]:
    """Return `(cuda, mps)` from the installed torch, or `(False, False)` when torch is missing."""
    if not has_module("torch"):
        return False, False
    import torch

    mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    return bool(torch.cuda.is_available()), mps


def host_devices() -> list[str]:
    """Devices the packages of this runtime env can use, for the `hello` reply."""
    found = ["cpu"]
    if has_module("onnxruntime"):
        import onnxruntime

        providers = onnxruntime.get_available_providers()
        found += [device for provider, device in ONNX_DEVICE_BY_PROVIDER.items() if provider in providers]
    cuda, mps = torch_availability()
    if cuda:
        found.append("cuda")
    if mps:
        found.append("mps")
    return sorted(set(found), key=found.index)
