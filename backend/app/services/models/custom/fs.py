"""Read-only folder listing for the model picker (CM-06), limited to an allow-list of roots.

Allowed: the user's home, mounted volumes (`/Volumes`, `/mnt`, `/media`, `/run/media`, Windows drive letters) and the
app home. Paths are resolved first, so `..` segments and symlinks cannot escape the allow-list.
"""

from __future__ import annotations

import os
import string
import sys
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.core.errors import ApiError

MODEL_SUFFIXES = {
    ".onnx": "onnx",
    ".tflite": "tflite",
    ".keras": "keras",
    ".h5": "keras",
    ".pt": "torch",
    ".pth": "torch",
    ".torchscript": "torch",
    ".py": "adapter",
}


def allowed_roots(settings: Settings) -> list[Path]:
    """Resolved roots the picker may show."""
    candidates = [Path.home(), settings.home, settings.effective_models_dir]
    if sys.platform == "darwin":
        candidates.append(Path("/Volumes"))
    elif sys.platform.startswith("win"):
        candidates += [Path(f"{letter}:\\") for letter in string.ascii_uppercase if Path(f"{letter}:\\").exists()]
    else:
        candidates += [Path("/mnt"), Path("/media"), Path("/run/media")]
    roots: list[Path] = []
    for candidate in candidates:
        try:
            if candidate.exists():
                roots.append(candidate.resolve())
        except OSError:
            continue
    return roots


def is_allowed(path: Path, roots: list[Path]) -> bool:
    """Whether a resolved path lies inside one of the roots."""
    return any(path == root or path.is_relative_to(root) for root in roots)


def looks_like(entry: Path) -> str | None:
    """A cheap, extension-level guess of what an entry is (the real sniff happens in `inspect`)."""
    if entry.is_dir():
        if (entry / "saved_model.pb").is_file():
            return "tf_savedmodel"
        if (entry / "config.json").is_file():
            return "hf_detector"
        return None
    return MODEL_SUFFIXES.get(entry.suffix.lower())


def list_directory(settings: Settings, requested: str | None) -> dict[str, Any]:
    """List one folder.

    Raises:
        ApiError: `403 path_not_allowed` outside the allow-list, `404 path_not_found`, `422 not_a_directory`.
    """
    roots = allowed_roots(settings)
    raw = Path(requested).expanduser() if requested else Path.home()
    try:
        path = raw.resolve()
    except (OSError, RuntimeError) as error:
        raise ApiError("path_not_found", f"'{raw}' cannot be resolved.", 404, {"path": str(raw)}) from error
    if not is_allowed(path, roots):
        raise ApiError(
            "path_not_allowed", "That folder is outside your home folder and mounted volumes.", 403, {"path": str(path)}
        )
    if not path.exists():
        raise ApiError("path_not_found", f"'{path}' does not exist.", 404, {"path": str(path)})
    if not path.is_dir():
        raise ApiError("not_a_directory", f"'{path}' is not a folder.", 422, {"path": str(path)})
    entries: list[dict[str, Any]] = []
    try:
        children = sorted(os.scandir(path), key=lambda e: (not e.is_dir(follow_symlinks=False), e.name.lower()))
    except PermissionError as error:
        raise ApiError(
            "path_not_allowed", "You do not have permission to read that folder.", 403, {"path": str(path)}
        ) from error
    for child in children:
        entry_path = Path(child.path)
        try:
            is_dir = child.is_dir()
            item: dict[str, Any] = {"name": child.name, "kind": "dir" if is_dir else "file"}
            if not is_dir:
                item["size"] = child.stat().st_size
            kind = looks_like(entry_path)
            if kind:
                item["looks_like"] = kind
        except OSError:
            continue
        entries.append(item)
    parent = path.parent if path.parent != path and is_allowed(path.parent, roots) else None
    return {"path": str(path), "parent": str(parent) if parent else None, "entries": entries}
