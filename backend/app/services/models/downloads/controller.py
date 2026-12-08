"""Use cases of downloads: start (with licence and token checks), pause, resume, cancel and read."""

from __future__ import annotations

import shutil

from pydantic import SecretStr
from sqlalchemy import Engine

from app.core.config import Settings
from app.core.db import session_scope
from app.core.errors import ApiError
from app.core.events import insert_event
from app.core.ids import new_id
from app.core.logging import register_secret
from app.core.secrets import vault
from app.core.timeutil import iso_z, utcnow
from app.services.models.cache import store
from app.services.models.catalog import loader
from app.services.models.catalog.models import ModelRecord
from app.services.models.catalog.schema import CatalogEntry
from app.services.models.downloads import repository, runner
from app.services.models.downloads.models import Download
from app.services.models.downloads.schemas import DownloadList, ModelDownloadOut, StartOut, StartRequest
from app.services.models.providers.registry import AUTH_HELP

TOKEN_TTL_S = 600.0
TOKEN_KEY = "download_token"


def _entry(catalog_id: str) -> CatalogEntry:
    entry = loader.find(catalog_id)
    if entry is None:
        raise ApiError(
            "catalog_entry_not_found", f"'{catalog_id}' is not in the catalog.", 404, {"catalog_id": catalog_id}
        )
    return entry


def _token_needed(entry: CatalogEntry) -> ApiError:
    kind = entry.requires_token or "huggingface"
    return ApiError(
        "token_required", "This model needs a token.", 400, {"provider": kind, "help_url": AUTH_HELP.get(kind)}
    )


def _hold_token(download_id: str, token: SecretStr) -> None:
    """Keep the token in memory until the worker takes it once."""
    value = token.get_secret_value()
    register_secret(value)
    vault.put(download_id, {TOKEN_KEY: value}, TOKEN_TTL_S)


def start(settings: Settings, engine: Engine, request: StartRequest) -> StartOut:
    """`POST /downloads`.

    Raises:
        ApiError: `404 catalog_entry_not_found`, `400 license_not_accepted`, `400 token_required`,
            `409 already_ready`, `409 download_in_progress` or `507 disk_full`.
    """
    entry = _entry(request.catalog_id)
    if entry.requires_token and request.token is None:
        raise _token_needed(entry)
    with session_scope(engine) as session:
        record = store.row_for(session, entry.id)
    if record is not None and record.state == "ready" and record.revision == entry.revision:
        raise ApiError("already_ready", "This model is already downloaded.", 409, {"model_id": record.id})
    if not request.accept_license and (record is None or record.license_accepted_at is None):
        raise ApiError(
            "license_not_accepted",
            f"Accept the {entry.license.spdx} licence to download this model.",
            400,
            {"license": entry.license.spdx, "url": entry.license.url},
        )
    previous = repository.latest_for(engine, entry.id)
    if previous is not None and previous.status in ("queued", "running"):
        raise ApiError("download_in_progress", "This model is already downloading.", 409, {"download_id": previous.id})
    have = store.folder_size(store.partial_dir(settings, entry))
    settings.effective_models_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(settings.effective_models_dir).free
    if free < entry.size_bytes - have:
        raise ApiError(
            "disk_full",
            "There is not enough free disk space.",
            507,
            {"free_bytes": free, "needed_bytes": entry.size_bytes - have},
        )
    with session_scope(engine) as session:
        record = store.row_for(session, entry.id)
        if record is None:
            record = ModelRecord(id=new_id("mdl"), origin="catalog", catalog_id=entry.id, license_accepted_at=utcnow())
        record.name = entry.name
        record.family = entry.family
        record.format = entry.format
        record.runtime = entry.runtime
        record.license = entry.license.spdx
        record.task = entry.task
        record.state = "partial"
        record.license_accepted_at = record.license_accepted_at or utcnow()
        session.add(record)
        model_id = record.id
    download = Download(
        id=previous.id if previous else new_id("dl"),
        model_id=model_id,
        catalog_id=entry.id,
        provider=entry.source.provider,
        status="queued",
        bytes_done=have,
        bytes_total=entry.size_bytes,
        files_total=len(entry.files),
        needs_token=request.token is not None,
        created_at=previous.created_at if previous else utcnow(),
    )
    if request.token is not None:
        _hold_token(download.id, request.token)
    repository.save(engine, download)
    insert_event(engine, download.id, "status", {"status": "queued", "error_code": None})
    return StartOut(download_id=download.id, status="queued", resumed=previous is not None or have > 0)


def require(engine: Engine, download_id: str) -> Download:
    """The row or `404 download_not_found`."""
    row = repository.get(engine, download_id)
    if row is None:
        raise ApiError("download_not_found", f"Download '{download_id}' was not found.", 404)
    return row


def view(row: Download) -> ModelDownloadOut:
    """The API view of a row."""
    entry = loader.find(row.catalog_id)
    return ModelDownloadOut(
        id=row.id,
        catalog_id=row.catalog_id,
        name=entry.name if entry else row.catalog_id,
        status=row.status,
        bytes_done=row.bytes_done,
        bytes_total=row.bytes_total,
        files_done=row.files_done,
        files_total=row.files_total,
        error_code=row.error_code,
        needs_token=row.needs_token,
        created_at=iso_z(row.created_at) or "",
        updated_at=iso_z(row.updated_at) or "",
    )


def list_downloads(engine: Engine) -> DownloadList:
    """`GET /downloads`."""
    return DownloadList(items=[view(row) for row in repository.list_all(engine)])


def is_finished(engine: Engine, download_id: str) -> bool:
    """Whether the event stream can end."""
    row = repository.get(engine, download_id)
    return row is None or row.status not in ("queued", "running")


def pause(engine: Engine, download_id: str) -> None:
    """`POST /downloads/{id}/pause`.

    Raises:
        ApiError: `409 not_running`.
    """
    row = require(engine, download_id)
    if row.status == "queued":
        vault.take(download_id)
        runner.finish(engine, download_id, "paused")
    elif row.status == "running":
        repository.patch(engine, download_id, requested="pause")
    else:
        raise ApiError("not_running", "The download is not running.", 409)


def resume(engine: Engine, download_id: str, token: SecretStr | None) -> StartOut:
    """`POST /downloads/{id}/resume`.

    Raises:
        ApiError: `409 not_paused` or `400 token_required`.
    """
    row = require(engine, download_id)
    if row.status not in ("paused", "failed"):
        raise ApiError("not_paused", "The download is not paused.", 409)
    if row.needs_token and token is None:
        raise _token_needed(_entry(row.catalog_id))
    if token is not None:
        _hold_token(download_id, token)
    repository.patch(
        engine, download_id, status="queued", error_code=None, requested=None, needs_token=token is not None
    )
    insert_event(engine, download_id, "status", {"status": "queued", "error_code": None})
    return StartOut(download_id=download_id, status="queued", resumed=True)


def cancel(settings: Settings, engine: Engine, download_id: str, delete_partial: bool) -> None:
    """`POST /downloads/{id}/cancel`.

    Raises:
        ApiError: `409 not_running` for finished downloads.
    """
    row = require(engine, download_id)
    if row.status == "running":
        repository.patch(engine, download_id, requested="cancel", delete_partial=delete_partial)
        return
    if row.status not in ("queued", "paused", "failed"):
        raise ApiError("not_running", "The download already finished.", 409)
    vault.take(download_id)
    runner.finish(engine, download_id, "cancelled")
    if delete_partial:
        runner.discard_partial(settings, engine, row.catalog_id)
