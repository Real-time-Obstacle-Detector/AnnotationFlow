"""Turns a `custom:<id>` model reference into something a runtime host can load, after checking it is safe to.

A model is runnable when its row says so, every pinned file still has the confirmed sha256 and its runtime env is
installed. A changed file marks the model `broken`, a vanished one `missing` (docs: 04-custom-models/README).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import Engine

from app.core.config import Settings
from app.core.db import session_scope
from app.core.errors import ApiError
from app.core.timeutil import utcnow
from app.services.models.catalog.models import ModelFile, ModelRecord
from app.services.models.custom import repository, storage
from app.services.models.custom.spec_yaml import load_spec
from app.services.models.runtimes import controller as runtimes
from app.shared.model_spec import ModelSpec

CUSTOM_PREFIX = "custom:"


@dataclass(frozen=True)
class ResolvedModel:
    """A checked model: its spec and the payload of the host's `load` request."""

    model_id: str
    name: str
    runtime: str
    spec: ModelSpec
    payload: dict[str, Any]


def base_dir(settings: Settings, record: ModelRecord) -> Path | None:
    """Folder that relative spec paths start from: the model folder for copies, none for links."""
    return storage.custom_dir(settings, record.id) if record.link_mode == "copy" else None


def spec_of(record: ModelRecord) -> ModelSpec:
    """The stored spec of a custom model."""
    return load_spec(record.spec_yaml or "")


def file_state(
    settings: Settings, record: ModelRecord, files: list[ModelFile], full_hash: bool
) -> tuple[str, str | None]:
    """Return `(state, reason)` from the files on disk.

    Args:
        full_hash: Re-hash every file. Without it only existence and size are checked (cheap, for listings).
    """
    folder = base_dir(settings, record)
    for file in files:
        path = storage.resolve_member(folder, file.rel_path)
        if not path.exists():
            return "missing", f"{path.name} is no longer on disk."
        changed = storage.size_of(path) != file.size_bytes or (full_hash and storage.hash_path(path) != file.sha256)
        if changed:
            return "broken", f"{path.name} changed on disk; review the model and confirm it again."
    return "ready", None


def refresh_state(settings: Settings, engine: Engine, model_id: str, full_hash: bool) -> tuple[ModelRecord, str | None]:
    """Re-check a model's files and store the new state.

    A model that was found `broken` stays broken until the user confirms it again (`verify`), even if a cheap
    size check would pass.

    Raises:
        ApiError: `404 model_not_found`.
    """
    with session_scope(engine) as session:
        record = repository.get(session, model_id)
        if record is None or record.origin != "custom":
            raise ApiError("model_not_found", f"Model '{model_id}' was not found.", 404, {"model_id": model_id})
        if record.state == "copying":
            return record, "The files are still being copied."
        state, reason = file_state(settings, record, repository.files_of(session, model_id), full_hash)
        if record.state == "broken" and state == "ready" and not full_hash:
            return record, "The files changed on disk; review the model and confirm it again."
        record.state = state
        session.add(record)
        return record, reason


def runtime_payload(settings: Settings, record: ModelRecord, spec: ModelSpec) -> dict[str, Any]:
    """The `spec` object of a `load` request: absolute paths only, nothing the host must look up."""
    folder = base_dir(settings, record)
    payload: dict[str, Any] = {
        "format": spec.format,
        "path": str(storage.resolve_member(folder, spec.files.model)),
        "classes": spec.class_list or None,
        "input": spec.input.model_dump(mode="json") if spec.input else None,
        "output": spec.output.model_dump(mode="json") if spec.output else None,
    }
    if spec.files.adapter:
        payload["adapter"] = {
            "path": str(storage.resolve_member(folder, spec.files.adapter)),
            "sha256": spec.files.sha256.get(spec.files.adapter),
        }
    if spec.variant:
        payload["extra"] = {"variant": spec.variant}
    return payload


def resolve(settings: Settings, engine: Engine, model_ref: str) -> ResolvedModel:
    """Check a model reference and return the loadable model.

    Raises:
        ApiError: `404 model_not_found`, `409 model_not_ready` (wrong source, broken, missing or still copying) or
            `409 runtime_missing` (with `details.runtime`).
    """
    if not model_ref.startswith(CUSTOM_PREFIX):
        raise ApiError(
            "model_not_ready",
            f"Model '{model_ref}' is not available yet.",
            409,
            {"model_ref": model_ref, "download_required": model_ref.startswith("catalog:")},
        )
    record, reason = refresh_state(settings, engine, model_ref.removeprefix(CUSTOM_PREFIX), full_hash=True)
    if record.state != "ready":
        raise ApiError(
            "model_not_ready",
            reason or f"Model '{record.name}' is {record.state}.",
            409,
            {"model_ref": model_ref, "state": record.state},
        )
    spec = spec_of(record)
    assert spec.runtime is not None
    if not runtimes.is_ready(settings, engine, spec.runtime):
        raise ApiError(
            "runtime_missing",
            f"Install the {spec.runtime} runtime to run '{record.name}'.",
            409,
            {"model_ref": model_ref, "runtime": spec.runtime},
        )
    with session_scope(engine) as session:
        stored = repository.get(session, record.id)
        if stored is not None:
            stored.last_used_at = utcnow()
            session.add(stored)
    return ResolvedModel(record.id, record.name, spec.runtime, spec, runtime_payload(settings, record, spec))
