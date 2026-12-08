"""Where runtime envs live and what they contain: `<home>/runtimes/<env>/{venv,code,ready.json}` (D24)."""

from __future__ import annotations

import json
import platform
import shutil
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.shared.model_spec import RUNTIME_NAMES

BACKEND_DIR = Path(__file__).resolve().parents[4]
RUNTIME_SOURCE_DIR = BACKEND_DIR / "runtimes"
PROTOCOL_VERSION = 1


def runtimes_dir(settings: Settings) -> Path:
    """Folder that holds one sub-folder per runtime env."""
    return settings.home / "runtimes"


def env_dir(settings: Settings, name: str) -> Path:
    """Folder of one runtime env."""
    return runtimes_dir(settings) / name


def venv_python(settings: Settings, name: str) -> Path:
    """Python interpreter of the env's virtual environment (`bin/python` or `Scripts/python.exe`)."""
    venv = env_dir(settings, name) / "venv"
    return venv / "Scripts" / "python.exe" if sys.platform.startswith("win") else venv / "bin" / "python"


def code_dir(settings: Settings, name: str) -> Path:
    """Folder that contains the copied `runtimes/` package; the host runs with this as its working directory."""
    return env_dir(settings, name) / "code"


def ready_marker(settings: Settings, name: str) -> Path:
    """File written after a successful install (and smoke test)."""
    return env_dir(settings, name) / "ready.json"


def hosts_dir(settings: Settings) -> Path:
    """Folder where running hosts register themselves so every process can list and stop them."""
    return runtimes_dir(settings) / "hosts"


@lru_cache
def manifest() -> dict[str, Any]:
    """The runtime manifest (`backend/runtimes/manifest.json`): Python version, sizes, required packages."""
    data: dict[str, Any] = json.loads((RUNTIME_SOURCE_DIR / "manifest.json").read_text(encoding="utf-8"))
    return data


def runtime_entry(name: str) -> dict[str, Any]:
    """Manifest entry of one runtime.

    Raises:
        KeyError: For an unknown runtime name.
    """
    if name not in RUNTIME_NAMES:
        raise KeyError(name)
    entry: dict[str, Any] = manifest()["runtimes"][name]
    return entry


def platform_key(has_cuda: bool, os_name: str | None = None, machine: str | None = None) -> str | None:
    """Return the requirements platform key, or `None` when the platform is unsupported (D10).

    Keys: `macos-arm64`, `linux-cpu`, `linux-cuda`, `windows-cpu`, `windows-cuda`.
    """
    os_name = os_name or sys.platform
    machine = (machine or platform.machine()).lower()
    if os_name == "darwin":
        return "macos-arm64" if machine in ("arm64", "aarch64") else None
    if os_name.startswith("linux"):
        return "linux-cuda" if has_cuda else "linux-cpu"
    if os_name.startswith("win"):
        return "windows-cuda" if has_cuda else "windows-cpu"
    return None


def nvidia_present() -> bool:
    """Whether an NVIDIA driver tool is on PATH (used to resolve `accelerator: auto`)."""
    return shutil.which("nvidia-smi") is not None


def requirements_file(name: str, key: str) -> Path:
    """Path of the requirements file of an env for a platform key."""
    return RUNTIME_SOURCE_DIR / name / f"requirements-{key}.txt"
