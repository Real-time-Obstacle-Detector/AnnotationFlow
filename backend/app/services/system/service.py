"""Machine facts for `/system/info`: OS, CPU, RAM, GPUs and available accelerators.

`psutil` provides CPU and RAM; GPUs come from `nvidia-smi` or `system_profiler`
when present. Detection is best effort and cached for 60 seconds.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
import time
from typing import Any

import psutil

from app.services.system.schemas import GpuInfo

_CACHE_TTL_S = 60.0
_gpu_cache: tuple[float, list[GpuInfo]] | None = None


def _run(command: list[str]) -> str:
    """Run a command and return stdout, or an empty string when it fails."""
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=5, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _nvidia_gpus() -> list[GpuInfo]:
    """List NVIDIA GPUs through `nvidia-smi`."""
    if shutil.which("nvidia-smi") is None:
        return []
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    gpus: list[GpuInfo] = []
    for line in out.splitlines():
        name, _, memory = line.partition(",")
        if name.strip():
            gpus.append(
                GpuInfo(vendor="nvidia", name=name.strip(), memory_mb=int(memory) if memory.strip().isdigit() else None)
            )
    return gpus


def _macos_gpus() -> list[GpuInfo]:
    """List GPUs on macOS through `system_profiler`."""
    out = _run(["system_profiler", "SPDisplaysDataType", "-json"])
    if not out:
        return []
    try:
        entries: list[dict[str, Any]] = json.loads(out).get("SPDisplaysDataType", [])
    except json.JSONDecodeError:
        return []
    return [
        GpuInfo(
            vendor="apple" if "apple" in str(entry.get("sppci_model", "")).lower() else "other",
            name=str(entry.get("sppci_model", "GPU")),
        )
        for entry in entries
    ]


def detect_gpus(force: bool = False) -> list[GpuInfo]:
    """Return detected GPUs, cached for 60 seconds."""
    global _gpu_cache
    now = time.monotonic()
    if not force and _gpu_cache and now - _gpu_cache[0] < _CACHE_TTL_S:
        return _gpu_cache[1]
    gpus = _nvidia_gpus()
    if sys.platform == "darwin":
        gpus += _macos_gpus()
    _gpu_cache = (now, gpus)
    return gpus


def accelerators(gpus: list[GpuInfo]) -> list[str]:
    """Return the accelerators this machine can offer (D9): cpu always, mps/coreml on Apple Silicon, cuda on NVIDIA."""
    found = ["cpu"]
    if sys.platform == "darwin" and platform.machine() == "arm64":
        found += ["mps", "coreml"]
    if any(gpu.vendor == "nvidia" for gpu in gpus):
        found += ["cuda"]
    return found


def machine_facts() -> dict[str, Any]:
    """Return OS, architecture, CPU cores and RAM (MB)."""
    memory = psutil.virtual_memory()
    return {
        "os": sys.platform,
        "arch": platform.machine(),
        "cpu_cores": psutil.cpu_count(logical=True) or 1,
        "ram_total_mb": int(memory.total / 1_048_576),
        "ram_free_mb": int(memory.available / 1_048_576),
    }
