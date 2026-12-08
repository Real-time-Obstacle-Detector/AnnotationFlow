"""Loads `catalog.json` once. A bad entry is logged and skipped so one typo never stops the app."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

from pydantic import ValidationError

from app.services.models.catalog.schema import CatalogEntry

log = logging.getLogger("annotationflow.catalog")
CATALOG_PATH = Path(__file__).with_name("catalog.json")


def parse_entries(data: dict[str, object]) -> dict[str, CatalogEntry]:
    """Validate the raw document into `{id: entry}`, skipping invalid entries."""
    entries: dict[str, CatalogEntry] = {}
    models = data.get("models")
    for raw in models if isinstance(models, list) else []:
        try:
            entry = CatalogEntry.model_validate(raw)
        except ValidationError as error:
            log.error("catalog entry %s is invalid: %s", raw.get("id", "?"), error)
            continue
        if entry.id in entries:
            log.error("catalog entry %s is listed twice", entry.id)
            continue
        entries[entry.id] = entry
    return entries


@lru_cache
def _load(path: Path) -> dict[str, CatalogEntry]:
    return parse_entries(json.loads(path.read_text(encoding="utf-8")))


_path = CATALOG_PATH


def set_catalog_path(path: Path | None) -> None:
    """Use another catalog file (tests); `None` restores the shipped one."""
    global _path
    _path = path or CATALOG_PATH
    _load.cache_clear()


def all_entries() -> dict[str, CatalogEntry]:
    """Every valid entry, shown or not."""
    return _load(_path)


def visible_entries() -> list[CatalogEntry]:
    """Entries the UI may show, in catalog order."""
    return [entry for entry in all_entries().values() if entry.visible]


def find(catalog_id: str) -> CatalogEntry | None:
    """A visible entry by id."""
    entry = all_entries().get(catalog_id)
    return entry if entry is not None and entry.visible else None
