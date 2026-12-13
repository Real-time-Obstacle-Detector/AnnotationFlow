"""Shared paths and helpers for the fire hydrant experiments.

Dataset: Roboflow `abtinzandi/fire-hydrant-pglp2` version 2 in YOLOv8 format (train/valid/test).
Set FIRE_HYDRANT_DIR to its folder (default: ~/Desktop/FireHydrant). Photos and trained weights are written
under FIRE_HYDRANT_WORK (default: ~/.cache/fire-hydrant-experiments), never into the repository.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DATA = Path(os.environ.get("FIRE_HYDRANT_DIR", Path.home() / "Desktop/FireHydrant"))
WORK = Path(os.environ.get("FIRE_HYDRANT_WORK", Path.home() / ".cache/fire-hydrant-experiments"))
APP_HOME = Path(os.environ.get("ANNOTATIONFLOW_HOME", Path.home() / ".annotationflow"))
SPLITS = ("train", "valid", "test")


def flat(name: str, splits: tuple[str, ...]) -> Path:
    """Copy the images and labels of the given splits into one folder under WORK."""
    root = WORK / name
    shutil.rmtree(root, ignore_errors=True)
    for part in ("images", "labels"):
        (root / part).mkdir(parents=True)
        for split in splits:
            for path in (DATA / split / part).iterdir():
                if not path.name.startswith("."):
                    shutil.copy(path, root / part / path.name)
    return root


def scrub(data: bytes) -> bytes:
    """Replace the user's home directory before a record is stored."""
    return data.replace(str(Path.home()).encode(), b"~")


def store(source: Path, target: Path) -> None:
    """Store one record file, gzip-compressed when the target ends in .gz."""
    data = scrub(source.read_bytes())
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(gzip.compress(data, mtime=0) if target.suffix == ".gz" else data)


def load_json_gz(path: Path) -> dict:
    """Read a gzip-compressed JSON record."""
    return json.loads(gzip.decompress(path.read_bytes()))
