"""File handling of the imports service: the manifest, storing files and the import report.

An import lives in `<home>/imports/<id>/`:

    files/          the image files (or nothing when every entry is a reference)
    manifest.json   ordered entries: name, path, optional group id, source label
    download/       raw downloads (archives, videos, Drive files) before ingest
    thumbs/         cached WebP thumbnails
    logs/           `job.jsonl` and `import.txt` written while the import runs

The manifest keeps the upload order and the group id that video frames share, so
the split stage can keep near-identical frames together. Manifest version 1 (a bare
`{"files": [names]}` list from Phase 0) is still read.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

from app.shared.hashing import file_sha256
from app.shared.imageio import is_supported_image

MANIFEST = "manifest.json"
FILES_DIR = "files"
DOWNLOAD_DIR = "download"
THUMBS_DIR = "thumbs"
MAX_SKIPPED_SAMPLES = 200


@dataclass
class Entry:
    """One image of an import.

    Attributes:
        name: Unique display name inside the import.
        path: File path relative to `files/`, or absolute when `ref` is true.
        ref: Whether the file is read in place (folder import in reference mode).
        group_id: Shared by frames of one video; `None` for ordinary images.
        source: Where it came from (`upload`, `folder`, `archive:<name>`, `video:<name>`, `gdrive`).
    """

    name: str
    path: str
    ref: bool = False
    group_id: str | None = None
    source: str = "upload"


@dataclass
class Manifest:
    """The ordered entries of an import and what was skipped while ingesting."""

    entries: list[Entry] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)
    skipped_samples: list[dict[str, str]] = field(default_factory=list)

    def add_skipped(self, name: str, reason: str) -> None:
        """Count a skipped file and keep a bounded sample for the report."""
        self.skipped[reason] += 1
        if len(self.skipped_samples) < MAX_SKIPPED_SAMPLES:
            self.skipped_samples.append({"name": name, "reason": reason})

    def names(self) -> set[str]:
        """Return the entry names already taken."""
        return {entry.name for entry in self.entries}


def file_id(name: str) -> str:
    """Return the stable id of a file inside an import (hash of its unique name)."""
    return "f_" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:12]


def safe_name(filename: str | None) -> str:
    """Return the final path component of an uploaded name (never a path), or `upload`."""
    name = Path((filename or "upload").replace("\\", "/")).name
    return name if name not in ("", ".", "..") else "upload"


def unique_name(name: str, taken: set[str]) -> str:
    """Return `name`, or `stem_2.ext`, `stem_3.ext`, ... when it is already taken."""
    candidate, counter = name, 2
    while candidate in taken:
        candidate = f"{Path(name).stem}_{counter}{Path(name).suffix}"
        counter += 1
    return candidate


def load_manifest(import_dir: Path) -> Manifest:
    """Read `manifest.json`; an import without one yields an empty manifest."""
    path = import_dir / MANIFEST
    if not path.exists():
        return Manifest()
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if "entries" in raw:
        entries = [Entry(**entry) for entry in raw["entries"]]
    else:  # version 1: names only
        entries = [Entry(name=name, path=name) for name in raw.get("files", [])]
    return Manifest(
        entries=entries,
        skipped=Counter(raw.get("skipped", {})),
        skipped_samples=list(raw.get("skipped_samples", [])),
    )


def save_manifest(import_dir: Path, manifest: Manifest) -> None:
    """Write `manifest.json` (entries, skip counts and a bounded sample of skipped files)."""
    import_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 2,
        "entries": [asdict(entry) for entry in manifest.entries],
        "skipped": dict(manifest.skipped),
        "skipped_samples": manifest.skipped_samples,
    }
    (import_dir / MANIFEST).write_text(json.dumps(payload), encoding="utf-8")


def entry_path(import_dir: Path, entry: Entry) -> Path:
    """Return the real file path of an entry."""
    return Path(entry.path) if entry.ref else import_dir / FILES_DIR / entry.path


def store_files(
    import_dir: Path,
    files: Iterable[tuple[str | None, BinaryIO]],
    only_images: bool = False,
    source: str = "upload",
) -> tuple[list[str], int, list[dict[str, str]]]:
    """Copy uploaded files into `<import_dir>/files`, appending to the manifest in upload order.

    Name clashes get a `_2`, `_3` suffix instead of overwriting. With `only_images`
    other types are not stored and are returned as skipped.

    Returns:
        `(stored_names_in_order, total_bytes, skipped)` where skipped is
        `[{"name", "reason"}]`.
    """
    target = import_dir / FILES_DIR
    target.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(import_dir)
    taken = manifest.names()
    names: list[str] = []
    skipped: list[dict[str, str]] = []
    total = 0
    for filename, handle in files:
        name = safe_name(filename)
        if only_images and not is_supported_image(name):
            manifest.add_skipped(name, "unsupported_type")
            skipped.append({"name": name, "reason": "unsupported_type"})
            continue
        stored = unique_name(name, taken)
        taken.add(stored)
        with (target / stored).open("wb") as destination:
            shutil.copyfileobj(handle, destination)
        total += (target / stored).stat().st_size
        names.append(stored)
        manifest.entries.append(Entry(name=stored, path=stored, source=source))
    save_manifest(import_dir, manifest)
    return names, total, skipped


def list_import_files(import_dir: Path) -> list[Path]:
    """Return the real files of an import in manifest order (those that still exist)."""
    manifest = load_manifest(import_dir)
    if manifest.entries:
        return [path for path in (entry_path(import_dir, entry) for entry in manifest.entries) if path.is_file()]
    target = import_dir / FILES_DIR  # no manifest: sorted directory listing
    return sorted(path for path in target.glob("*") if path.is_file()) if target.is_dir() else []


def file_groups(import_dir: Path) -> dict[str, str]:
    """Return `{file path: group_id}` for entries that carry a group (video frames)."""
    return {
        str(entry_path(import_dir, entry)): entry.group_id
        for entry in load_manifest(import_dir).entries
        if entry.group_id
    }


def build_report(import_dir: Path) -> dict[str, Any]:
    """Build the import report: counts, skipped by reason, exact duplicates and sources.

    `duplicates_in_import` counts files whose sha256 was already seen in the same
    import; the `validate` stage does the actual de-duplication.
    """
    manifest = load_manifest(import_dir)
    total_bytes = 0
    seen: set[str] = set()
    duplicates = 0
    present = 0
    for entry in manifest.entries:
        path = entry_path(import_dir, entry)
        if not path.is_file():
            continue
        present += 1
        total_bytes += path.stat().st_size
        digest = file_sha256(path)
        if digest in seen:
            duplicates += 1
        seen.add(digest)
    sources = Counter(entry.source.split(":", 1)[0] for entry in manifest.entries)
    return {
        "files": present,
        "bytes": total_bytes,
        "skipped": dict(manifest.skipped),
        "skipped_samples": manifest.skipped_samples,
        "duplicates_in_import": duplicates,
        "sources": dict(sources),
        "groups": len({entry.group_id for entry in manifest.entries if entry.group_id}),
    }
