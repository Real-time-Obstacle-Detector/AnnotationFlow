"""Where custom models live and how their files are hashed, copied and re-checked (CM-05, D23).

Copy mode stores the model under `<models_dir>/custom/<id>/` with a `manifest.json`; link mode keeps the original
path. Either way sha256 values are recorded, and a changed or missing file sets the model's state.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from app.core.config import Settings


def custom_dir(settings: Settings, model_id: str) -> Path:
    """Folder of one copied custom model."""
    return settings.effective_models_dir / "custom" / model_id


def hash_file(path: Path) -> str:
    """SHA-256 of one file, streamed."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_path(path: Path) -> str:
    """SHA-256 of a file, or a tree hash over the sorted relative paths and file hashes of a folder."""
    if path.is_file():
        return hash_file(path)
    digest = hashlib.sha256()
    for file in sorted(item for item in path.rglob("*") if item.is_file()):
        digest.update(file.relative_to(path).as_posix().encode("utf-8") + b"\0")
        digest.update(hash_file(file).encode("ascii"))
    return digest.hexdigest()


def size_of(path: Path) -> int:
    """Size in bytes of a file or the sum over a folder."""
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def copy_into(source: Path, folder: Path, name: str) -> Path:
    """Copy a file or folder to `folder/name` and return the new path."""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    if source.is_dir():
        shutil.copytree(source, target, symlinks=False, ignore_dangling_symlinks=True)
    else:
        shutil.copy2(source, target)
    return target


def write_manifest(folder: Path, entries: dict[str, tuple[str, int]]) -> None:
    """Write `manifest.json` with `{name: {sha256, size_bytes}}`."""
    payload = {name: {"sha256": sha, "size_bytes": size} for name, (sha, size) in entries.items()}
    (folder / "manifest.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def resolve_member(base: Path | None, member: str) -> Path:
    """Resolve a `files.*` entry: absolute paths as they are, relative ones inside the model folder."""
    path = Path(member)
    if path.is_absolute() or base is None:
        return path
    return base / member
