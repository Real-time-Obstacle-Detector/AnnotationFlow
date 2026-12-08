"""File helpers for stages that write new image files into the job's `work/` folder.

Stages write a new file per item (never overwriting an earlier stage's file) and
delete the earlier stage's intermediate afterwards unless `keep_intermediates` is on
(docs: 01-system-design/02-stage-graph section 2).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from app.pipeline.stage import JobContext
from app.shared.types import Item


def unique_path(directory: Path, name: str) -> Path:
    """Return `directory/name`, adding `_2`, `_3`, ... when the file already exists."""
    candidate = directory / name
    stem, suffix = Path(name).stem, Path(name).suffix
    counter = 2
    while candidate.exists():
        candidate = directory / f"{stem}_{counter}{suffix}"
        counter += 1
    return candidate


def params_hash(params: dict[str, Any]) -> str:
    """Return a short stable hash of an op's parameters for the item history."""
    return hashlib.sha1(json.dumps(params, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:10]


def commit_file(ctx: JobContext, item: Item, new_path: Path, width: int, height: int) -> None:
    """Point `item` at a freshly written file and drop its previous intermediate.

    The previous file is only deleted when it lives under this job's `work/` folder
    and `keep_intermediates` is off, so imported originals are never touched.
    """
    old = Path(item.path)
    item.path, item.name = str(new_path), new_path.name
    item.width, item.height = width, height
    item.bytes = new_path.stat().st_size
    item.sha256 = None
    if old != new_path and not ctx.settings.keep_intermediates and _inside(old, ctx.job_dir / "work"):
        old.unlink(missing_ok=True)


def _inside(path: Path, root: Path) -> bool:
    """Return whether `path` is under `root`."""
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True
