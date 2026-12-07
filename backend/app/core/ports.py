"""Ports: tiny interfaces through which one service reaches another without importing it.

Services must stay independent (import-linter enforces it). When the jobs service
needs an import's files or a preset's definition it asks a port; `app.bootstrap`
plugs the real implementation in at start-up.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from app.core.config import Settings


@dataclass(frozen=True)
class ImportInfo:
    """What the jobs service needs to know about an import."""

    id: str
    file_count: int
    dir: Path


class ImportsPort(Protocol):
    """Read access to imports."""

    def get(self, settings: Settings, import_id: str) -> ImportInfo | None:
        """Return the import, or `None` if the id is unknown."""
        ...

    def list_files(self, settings: Settings, import_id: str) -> list[Path]:
        """Return the image files of an import in stable order."""
        ...


class PresetsPort(Protocol):
    """Read access to presets."""

    def get_definition(self, settings: Settings, preset_id: str) -> dict[str, Any] | None:
        """Return the stored definition of a preset, or `None` if the id is unknown."""
        ...


_imports: ImportsPort | None = None
_presets: PresetsPort | None = None


def set_imports_port(port: ImportsPort) -> None:
    """Install the imports implementation."""
    global _imports
    _imports = port


def set_presets_port(port: PresetsPort) -> None:
    """Install the presets implementation."""
    global _presets
    _presets = port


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
