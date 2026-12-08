"""Streaming scan of `logs/job.jsonl` for the log search API.

The file is read line by line (never loaded whole), so a million lines stay cheap.
A first pass collects the byte offsets of matching lines; only the requested page
is then read back, which also makes newest-first order possible.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LEVEL_RANK = {"debug": 0, "info": 1, "warning": 2, "error": 3}


@dataclass(frozen=True)
class LogQuery:
    """Filters of one search.

    Attributes:
        tags: Keep records with any of these tags (`#detect` or `detect`); empty means all.
        level: Minimum level (`warning` keeps warnings and errors).
        q: Case-insensitive words; every word must occur in the message, image name or tag.
        image: Case-insensitive substring of the image name.
        stage: Exact stage name.
    """

    tags: tuple[str, ...] = ()
    level: str | None = None
    q: str | None = None
    image: str | None = None
    stage: str | None = None
    _words: tuple[str, ...] = field(init=False, default=(), repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_words", tuple((self.q or "").lower().split()))


def normalize_tag(tag: str) -> str:
    """Return a tag with exactly one leading `#`, lowercased."""
    return "#" + tag.strip().lstrip("#").lower()


def matches(record: dict[str, Any], query: LogQuery) -> bool:
    """Return whether a record passes every filter of `query`."""
    if query.tags and str(record.get("tag", "")).lower() not in {normalize_tag(tag) for tag in query.tags}:
        return False
    if query.level and LEVEL_RANK.get(str(record.get("level")), 0) < LEVEL_RANK.get(query.level, 0):
        return False
    if query.stage and record.get("stage") != query.stage:
        return False
    image = str(record.get("image") or "")
    if query.image and query.image.lower() not in image.lower():
        return False
    if query._words:
        haystack = f"{record.get('message', '')} {image} {record.get('tag', '')}".lower()
        return all(word in haystack for word in query._words)
    return True


def iter_lines(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield `(byte_offset, record)` for every readable line of a JSONL file."""
    if not path.exists():
        return
    with path.open("rb") as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                return
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # a half-written last line while the job is running
            if isinstance(record, dict):
                yield offset, record


def search(
    path: Path, query: LogQuery, page: int, page_size: int, newest_first: bool = False
) -> tuple[list[dict[str, Any]], int]:
    """Return one page of matching records and the total number of matches."""
    offsets = [offset for offset, record in iter_lines(path) if matches(record, query)]
    total = len(offsets)
    if newest_first:
        offsets.reverse()
    window = offsets[(page - 1) * page_size : page * page_size]
    items: list[dict[str, Any]] = []
    if window:
        with path.open("rb") as handle:
            for offset in window:
                handle.seek(offset)
                items.append(json.loads(handle.readline()))
    return items, total


def tag_counts(path: Path) -> list[dict[str, Any]]:
    """Return `[{tag, count, warnings, errors}]` in order of first appearance."""
    counts: dict[str, dict[str, Any]] = {}
    for _offset, record in iter_lines(path):
        entry = counts.setdefault(
            str(record.get("tag", "#job")), {"tag": record.get("tag", "#job"), "count": 0, "warnings": 0, "errors": 0}
        )
        entry["count"] += 1
        if record.get("level") == "warning":
            entry["warnings"] += 1
        elif record.get("level") == "error":
            entry["errors"] += 1
    return list(counts.values())
