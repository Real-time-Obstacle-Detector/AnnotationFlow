"""Ports: tiny interfaces through which one service reaches another without importing it.

Services must stay independent (import-linter enforces it). When the jobs service
needs an import's files or a preset's definition it asks a port; `app.bootstrap`
plugs the real implementation in at start-up.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from sqlalchemy import Engine

from app.core.config import Settings


@dataclass(frozen=True)
class ImportInfo:
    """What the jobs service needs to know about an import."""

    id: str
    file_count: int
    dir: Path
    status: str = "ready"


@dataclass(frozen=True)
class JobRef:
    """What the stats, logs and outputs services need to know about a job."""

    id: str
    status: str
    job_dir: Path


class ImportsPort(Protocol):
    """Read access to imports."""

    def get(self, settings: Settings, import_id: str) -> ImportInfo | None:
        """Return the import, or `None` if the id is unknown."""
        ...

    def list_files(self, settings: Settings, import_id: str) -> list[Path]:
        """Return the image files of an import in stable order."""
        ...

    def file_groups(self, settings: Settings, import_id: str) -> dict[str, str]:
        """Return `{file path: group_id}` for files that belong to a group (video frames)."""
        ...

    def resolve_file(self, settings: Settings, import_id: str, file_id: str) -> Path | None:
        """Return the path of one file of an import, or `None` when the import or file is unknown."""
        ...


class PresetsPort(Protocol):
    """Read access to presets."""

    def get_definition(self, settings: Settings, preset_id: str) -> dict[str, Any] | None:
        """Return the stored definition of a preset, or `None` if the id is unknown."""
        ...


class JobsPort(Protocol):
    """Read access to jobs (folder and status) for the services that report on them."""

    def get(self, settings: Settings, job_id: str) -> JobRef | None:
        """Return the job reference, or `None` if the id is unknown."""
        ...

    def models_in_use(self, settings: Settings) -> set[str]:
        """Model references (and refiner ids) of every queued or running job."""
        ...


class RuntimesPort(Protocol):
    """Read access to the runtime envs for `/system/info`."""

    def statuses(self, settings: Settings, engine: Engine) -> dict[str, dict[str, Any]]:
        """Return `{runtime: {"installed": bool, "providers": list[str] | None}}`."""
        ...


class ModelsPort(Protocol):
    """What the jobs service needs to know about the models of a run before it queues it."""

    def check_detect(self, settings: Settings, config: dict[str, Any]) -> None:
        """Raise an `ApiError` if the models of a detect stage cannot run (unknown, not ready, runtime missing)."""
        ...


_imports: ImportsPort | None = None
_presets: PresetsPort | None = None
_jobs: JobsPort | None = None
_runtimes: RuntimesPort | None = None
_models: ModelsPort | None = None


def set_imports_port(port: ImportsPort) -> None:
    """Install the imports implementation."""
    global _imports
    _imports = port


def set_presets_port(port: PresetsPort) -> None:
    """Install the presets implementation."""
    global _presets
    _presets = port


def set_jobs_port(port: JobsPort) -> None:
    """Install the jobs implementation."""
    global _jobs
    _jobs = port


def jobs_port() -> JobsPort:
    """Return the installed jobs port."""
    if _jobs is None:
        raise RuntimeError("jobs port is not wired; call app.bootstrap.wire_ports()")
    return _jobs


def imports_port() -> ImportsPort:
    """Return the installed imports port."""
    if _imports is None:
        raise RuntimeError("imports port is not wired; call app.bootstrap.wire_ports()")
    return _imports


def presets_port() -> PresetsPort:
    """Return the installed presets port."""
    if _presets is None:
        raise RuntimeError("presets port is not wired; call app.bootstrap.wire_ports()")
    return _presets


def set_runtimes_port(port: RuntimesPort) -> None:
    """Install the runtimes implementation."""
    global _runtimes
    _runtimes = port


def set_models_port(port: ModelsPort) -> None:
    """Install the models implementation."""
    global _models
    _models = port


def runtimes_port() -> RuntimesPort:
    """Return the installed runtimes port."""
    if _runtimes is None:
        raise RuntimeError("runtimes port is not wired; call app.bootstrap.wire_ports()")
    return _runtimes


def models_port() -> ModelsPort:
    """Return the installed models port."""
    if _models is None:
        raise RuntimeError("models port is not wired; call app.bootstrap.wire_ports()")
    return _models
