"""Downloaded catalog models as usable models: state checks, verify, remove and the loadable spec."""

from __future__ import annotations

import shutil
import time

from sqlalchemy import Engine

from app.core.config import Settings
from app.core.db import session_scope
from app.core.errors import ApiError
from app.core.timeutil import iso_z, utcnow
from app.services.models.cache import store
from app.services.models.cache.schemas import CacheModel, CacheOut, CachePartial
from app.services.models.catalog import loader
from app.services.models.catalog.models import ModelRecord
from app.services.models.catalog.schema import CatalogEntry
from app.services.models.custom.resolver import ResolvedModel
from app.services.models.custom.schemas import ModelOut
from app.services.models.downloads import repository as downloads
from app.services.models.runtimes import controller as runtimes
from app.services.models.runtimes import hosts
from app.shared.hashing import file_sha256
from app.shared.model_spec import FilesSpec, ModelSpec

CATALOG_PREFIX = "catalog:"
PARTIAL_TTL_S = 7 * 24 * 3600
# These runners read class names from the model itself: the ids of the library do not match a plain list.
LIBRARY_NAMES = frozenset({"hf_detector", "rfdetr"})


def file_state(settings: Settings, entry: CatalogEntry, full_hash: bool) -> tuple[str, str | None]:
    """`ready`, `missing` or `broken` from the files on disk."""
    folder = store.model_dir(settings, entry)
    for file in entry.files:
        path = folder / file.path
        if not path.is_file():
            return "missing", f"{file.path} is no longer on disk."
        if path.stat().st_size != file.size or (full_hash and file_sha256(path) != file.sha256):
            return "broken", f"{file.path} does not match its checksum; delete it and download again."
    return "ready", None


def refresh(settings: Settings, engine: Engine, record: ModelRecord, full_hash: bool) -> tuple[ModelRecord, str | None]:
    """Re-check a downloaded model and store the state. Unfinished downloads stay `partial`."""
    entry = loader.find(str(record.catalog_id))
    if entry is None:
        return record, "This model is no longer in the catalog."
    if record.state == "partial":
        return record, "The download is not finished."
    state: str
    reason: str | None
    if record.revision != entry.revision:
        state, reason = "broken", "The catalog has a newer version; download it again."
    else:
        state, reason = file_state(settings, entry, full_hash)
    if record.state == "broken" and state == "ready" and not full_hash:
        return record, "A checksum did not match; delete the model and download it again."
    with session_scope(engine) as session:
        stored = session.get(ModelRecord, record.id)
        if stored is not None:
            stored.state = state
            session.add(stored)
    record.state = state
    return record, reason


def to_out(settings: Settings, engine: Engine, record: ModelRecord) -> ModelOut:
    """The model list view of a catalog model."""
    record, reason = refresh(settings, engine, record, full_hash=False)
    entry = loader.find(str(record.catalog_id))
    status = runtimes.status_of(settings, engine, record.runtime)[0] if record.runtime else None
    return ModelOut(
        id=record.id,
        origin="catalog",
        catalog_id=record.catalog_id,
        name=record.name,
        format=record.format,
        runtime=record.runtime,
        runtime_status=status,
        classes=list(entry.classes) if entry else [],
        storage=None,
        state=record.state,
        state_reason=reason,
        path=record.path,
        size_bytes=record.size_bytes,
        added_at=iso_z(record.added_at) or "",
        last_used_at=iso_z(record.last_used_at),
    )


def clean_prompts(prompts: list[str] | None) -> list[str]:
    """Trimmed, non-empty prompts without repeats (ignoring case), in the user's order."""
    seen: dict[str, str] = {}
    for prompt in prompts or []:
        text = " ".join(prompt.split())
        if text:
            seen.setdefault(text.lower(), text)
    return list(seen.values())


def spec_for(
    settings: Settings, entry: CatalogEntry, prompts: list[str] | None = None, text_conf: float | None = None
) -> tuple[ModelSpec, dict[str, object]]:
    """The `ModelSpec` of a catalog entry and the host's `load` payload.

    Open-vocabulary models take the user's `prompts` as their classes.
    """
    opened = entry.task == "open_vocab_detect"
    classes = clean_prompts(prompts) if opened else list(entry.classes)
    folder = store.model_dir(settings, entry)
    path = folder if entry.primary == "." else folder / entry.primary
    spec = ModelSpec(
        name=entry.name,
        format=entry.format,
        files=FilesSpec(model=str(path)),
        classes=classes or "open",
        input=entry.input,
        output=entry.output,
        variant=entry.variant,
    )
    payload: dict[str, object] = {
        "format": entry.format,
        "path": str(path),
        "classes": None if entry.format in LIBRARY_NAMES or not classes else classes,
        "input": spec.input.model_dump(mode="json") if spec.input else None,
        "output": spec.output.model_dump(mode="json") if spec.output else None,
    }
    extra: dict[str, object] = {}
    if opened and entry.format == "ultralytics_pt":
        extra["open_vocab"] = entry.variant
    elif entry.variant:
        extra["variant"] = entry.variant
    if text_conf is not None:
        extra["text_threshold"] = text_conf
    if extra:
        payload["extra"] = extra
    return spec, payload


def resolve(
    settings: Settings,
    engine: Engine,
    model_ref: str,
    prompts: list[str] | None = None,
    text_conf: float | None = None,
) -> ResolvedModel:
    """Check a `catalog:<id>` reference.

    Raises:
        ApiError: `404 model_not_found`, `409 model_not_ready` (not downloaded or damaged), `409 runtime_missing`
            or `422 prompts_required` (an open-vocabulary model without text prompts).
    """
    catalog_id = model_ref.removeprefix(CATALOG_PREFIX)
    entry = loader.find(catalog_id)
    if entry is None:
        raise ApiError("model_not_found", f"'{catalog_id}' is not in the catalog.", 404, {"model_ref": model_ref})
    if entry.task == "open_vocab_detect" and not clean_prompts(prompts):
        raise ApiError("prompts_required", f"Type the objects '{entry.name}' should find.", 422)
    with session_scope(engine) as session:
        record = store.row_for(session, catalog_id)
    if record is not None:
        record, reason = refresh(settings, engine, record, full_hash=True)
    if record is None or record.state != "ready":
        raise ApiError(
            "model_not_ready",
            reason if record is not None and reason else f"Download '{entry.name}' first.",
            409,
            {"model_ref": model_ref, "download_required": True},
        )
    if not runtimes.is_ready(settings, engine, entry.runtime):
        raise ApiError(
            "runtime_missing",
            f"Install the {entry.runtime} runtime to run '{entry.name}'.",
            409,
            {"model_ref": model_ref, "runtime": entry.runtime},
        )
    with session_scope(engine) as session:
        stored = session.get(ModelRecord, record.id)
        if stored is not None:
            stored.last_used_at = utcnow()
            session.add(stored)
    spec, payload = spec_for(settings, entry, prompts, text_conf)
    return ResolvedModel(record.id, entry.name, entry.runtime, spec, payload)


def remove(settings: Settings, engine: Engine, record: ModelRecord) -> None:
    """Uninstall: unload, forget and delete the files.

    Raises:
        ApiError: `409 download_in_progress`.
    """
    active = downloads.latest_for(engine, str(record.catalog_id))
    if active is not None and active.status in ("queued", "running"):
        raise ApiError("download_in_progress", "Cancel the download first.", 409, {"download_id": active.id})
    for host in hosts.list_hosts(settings):
        if host["model_id"] == record.id:
            hosts.stop_host(settings, host["host_id"])
    if active is not None:
        downloads.patch(engine, active.id, status="cancelled")
    with session_scope(engine) as session:
        store.delete_model(session, settings, record)


def usage(settings: Settings, engine: Engine) -> CacheOut:
    """`GET /models/cache`: disk use per downloaded model and the unfinished files."""
    with session_scope(engine) as session:
        records = store.catalog_rows(session)
    models = [
        CacheModel(
            model_id=r.id,
            catalog_id=str(r.catalog_id),
            name=r.name,
            size_bytes=store.folder_size(settings.effective_models_dir / "catalog" / str(r.catalog_id)),
            last_used_at=iso_z(r.last_used_at),
        )
        for r in records
    ]
    partials = [
        CachePartial(
            catalog_id=folder.name,
            bytes=store.folder_size(folder),
            age_days=round((time.time() - folder.stat().st_mtime) / 86400, 1),
        )
        for folder in sorted(store.partial_root(settings).glob("*"))
        if folder.is_dir()
    ]
    root = settings.effective_models_dir
    root.mkdir(parents=True, exist_ok=True)
    return CacheOut(
        dir=str(root),
        total_bytes=sum(m.size_bytes for m in models) + sum(p.bytes for p in partials),
        free_bytes=shutil.disk_usage(root).free,
        models=models,
        partials=partials,
    )


def clean_partials(settings: Settings, engine: Engine, older_than_s: float = PARTIAL_TTL_S) -> int:
    """Delete partial files older than seven days that no download is using; returns the bytes freed."""
    freed = 0
    for folder in store.partial_root(settings).glob("*"):
        active = downloads.latest_for(engine, folder.name)
        in_use = active is not None and active.status in ("queued", "running")
        newest = max((p.stat().st_mtime for p in folder.rglob("*")), default=folder.stat().st_mtime)
        if not in_use and time.time() - newest >= older_than_s:
            freed += store.folder_size(folder)
            shutil.rmtree(folder, ignore_errors=True)
    return freed
