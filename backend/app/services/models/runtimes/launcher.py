"""Builds the command that starts a runtime host, with an override hook so tests can use the current interpreter."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from app.core.config import Settings
from app.services.models.runtimes import paths
from app.services.models.runtimes.host_client import Launch

LaunchOverride = Callable[[Settings, str], Launch]
_override: LaunchOverride | None = None


def set_launch_override(override: LaunchOverride | None) -> None:
    """Replace how hosts are started (tests run hosts in the test interpreter instead of an installed env)."""
    global _override
    _override = override


def launch_for(settings: Settings, runtime: str) -> Launch:
    """Return how to start the host of a runtime env."""
    if _override is not None:
        return _override(settings, runtime)
    return Launch(
        command=[str(paths.venv_python(settings, runtime)), "-m", "runtimes.host"],
        cwd=paths.code_dir(settings, runtime),
        env={
            "AF_RUNTIME_NAME": runtime,
            # A host only runs local files: Ultralytics must not go online, install packages by itself or
            # change the user's own Ultralytics settings.
            "YOLO_OFFLINE": "1",
            "YOLO_AUTOINSTALL": "False",
            "YOLO_CONFIG_DIR": str(paths.env_dir(settings, runtime) / "config"),
        },
    )


def host_python_exists(settings: Settings, runtime: str) -> bool:
    """Whether the env's interpreter is present on disk."""
    return Path(paths.venv_python(settings, runtime)).is_file()
