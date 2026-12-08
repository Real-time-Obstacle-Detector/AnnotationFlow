"""Use cases of the catalog: the filtered model list and one model card, with their state on this machine."""

from __future__ import annotations

import math
from typing import Literal

from sqlalchemy import Engine

from app.core.config import Settings
from app.core.db import session_scope
from app.core.errors import ApiError
from app.core.timeutil import iso_z
from app.services.models.cache import installed, store
from app.services.models.catalog import loader
from app.services.models.catalog.models import ModelRecord
from app.services.models.catalog.schema import CatalogEntry
from app.services.models.catalog.schemas import (
    ByteProgress,
    CatalogCard,
    CatalogItem,
    CatalogList,
    CatalogState,
    ClassesOut,
    FileOut,
    LicenseOut,
)
from app.services.models.downloads import repository as downloads
from app.services.models.runtimes import controller as runtimes


def tier_of(entry: CatalogEntry) -> Literal["light", "medium", "heavy"] | None:
    """Resource tier from measured numbers only (docs: models/README)."""
    ram, ms = entry.resources.est_ram_mb, entry.resources.est_cpu_ms
    if ram is None or ms is None:
        return None
    if ram < 600 and ms < 150:
        return "light"
    return "medium" if ram < 2048 and ms < 800 else "heavy"


def _item(settings: Settings, engine: Engine, entry: CatalogEntry, record: ModelRecord | None) -> CatalogItem:
    state: CatalogState = "not_downloaded"
    progress = None
    if record is not None:
        record, _ = installed.refresh(settings, engine, record, full_hash=False)
        if record.state == "ready":
            state = "ready"
        elif record.state in ("broken", "missing"):
            state = "broken" if record.state == "broken" else "missing"
        else:
            have = store.folder_size(store.partial_dir(settings, entry))
            have += store.folder_size(store.model_dir(settings, entry))
            state = "partial"
            progress = ByteProgress(bytes_done=min(have, entry.size_bytes), bytes_total=entry.size_bytes)
    return CatalogItem(
        id=entry.id,
        name=entry.name,
        family=entry.family,
        task=entry.task,
        summary=entry.summary,
        publisher=entry.publisher,
        license=LicenseOut(**entry.license.model_dump(), group=entry.license.group),
        runtime=entry.runtime,
        platform=entry.source.provider,
        size_bytes=entry.size_bytes,
        class_count=len(entry.classes),
        tier=tier_of(entry),
        state=state,
        progress=progress,
        requires_token=entry.requires_token,
        model_id=record.id if record else None,
    )


def list_catalog(
    settings: Settings,
    engine: Engine,
    family: str | None = None,
    task: str | None = None,
    license_group: str | None = None,
    runtime: str | None = None,
    state: str | None = None,
    q: str | None = None,
    page: int = 1,
    page_size: int = 100,
) -> CatalogList:
    """`GET /models/catalog`: Walksentry models first, then catalog order."""
    with session_scope(engine) as session:
        records = {str(r.catalog_id): r for r in store.catalog_rows(session)}
    needle = (q or "").strip().lower()
    entries = [
        e
        for e in loader.visible_entries()
        if (not family or e.family == family)
        and (not task or e.task == task)
        and (not license_group or e.license.group == license_group)
        and (not runtime or e.runtime == runtime)
        and (not needle or needle in e.name.lower() or any(needle in c.lower() for c in e.classes))
    ]
    entries.sort(key=lambda e: e.family != "rod")
    items = [_item(settings, engine, e, records.get(e.id)) for e in entries]
    if state:
        items = [i for i in items if i.state == state]
    start = (page - 1) * page_size
    return CatalogList(
        items=items[start : start + page_size],
        page=page,
        page_size=page_size,
        total=len(items),
        total_pages=max(1, math.ceil(len(items) / page_size)),
    )


def require(catalog_id: str) -> CatalogEntry:
    """A visible entry or `404 catalog_entry_not_found`."""
    entry = loader.find(catalog_id)
    if entry is None:
        raise ApiError(
            "catalog_entry_not_found", f"'{catalog_id}' is not in the catalog.", 404, {"catalog_id": catalog_id}
        )
    return entry


def card(settings: Settings, engine: Engine, catalog_id: str) -> CatalogCard:
    """`GET /models/catalog/{id}`."""
    entry = require(catalog_id)
    with session_scope(engine) as session:
        record = store.row_for(session, catalog_id)
    item = _item(settings, engine, entry, record)
    download = downloads.latest_for(engine, catalog_id)
    return CatalogCard(
        **item.model_dump(),
        source_url=entry.source_url,
        format=entry.format,
        classes=list(entry.classes),
        metrics=entry.metrics,
        resources=entry.resources,
        files=[FileOut(path=f.path, size=f.size, sha256=f.sha256) for f in entry.files],
        runtime_status=runtimes.status_of(settings, engine, entry.runtime)[0],
        license_accepted_at=iso_z(record.license_accepted_at) if record else None,
        download_id=download.id if download else None,
        download_status=download.status if download else None,
    )


def classes(catalog_id: str) -> ClassesOut:
    """`GET /models/catalog/{id}/classes`."""
    entry = require(catalog_id)
    if entry.task != "open_vocab_detect":
        return ClassesOut(names=list(entry.classes))
    lists = {"coco": loader.find("yolo26-n"), "rod": loader.find("rod-yolo26n")}
    return ClassesOut(kind="open", names=[], suggestions={k: list(v.classes) for k, v in lists.items() if v})
