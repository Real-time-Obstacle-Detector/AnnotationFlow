"""Pure file handling of the imports service: storing uploads and reading an import's file list."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterable
from pathlib import Path
from typing import BinaryIO

MANIFEST = "manifest.json"
FILES_DIR = "files"


def safe_name(filename: str | None) -> str:
    """Return the final path component of an uploaded name (never a path), or `upload`."""
    name = Path((filename or "upload").replace("\\", "/")).name
    return name if name not in ("", ".", "..") else "upload"


def store_files(import_dir: Path, files: Iterable[tuple[str | None, BinaryIO]]) -> tuple[list[str], int]:
    """Copy uploaded files into `<import_dir>/files`, keeping upload order.

    Name clashes get a `_2`, `_3` suffix instead of overwriting.

    Returns:
        `(stored_names_in_order, total_bytes)`; the order is saved in `manifest.json`.
    """
    target = import_dir / FILES_DIR
    target.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    total = 0
    for filename, handle in files:
        name = safe_name(filename)
        candidate, counter = name, 2
        while (target / candidate).exists():
            candidate = f"{Path(name).stem}_{counter}{Path(name).suffix}"
            counter += 1
        with (target / candidate).open("wb") as destination:
            shutil.copyfileobj(handle, destination)
        total += (target / candidate).stat().st_size
        names.append(candidate)
    (import_dir / MANIFEST).write_text(json.dumps({"files": names}), encoding="utf-8")
    return names, total


def list_import_files(import_dir: Path) -> list[Path]:
    """Return the files of an import in upload order (manifest), else sorted by name."""
    target = import_dir / FILES_DIR
    manifest = import_dir / MANIFEST
    if manifest.exists():
        names = json.loads(manifest.read_text(encoding="utf-8")).get("files", [])
        return [target / name for name in names if (target / name).is_file()]
    return sorted(path for path in target.glob("*") if path.is_file()) if target.is_dir() else []
