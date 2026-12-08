"""Use cases of the custom-model service (CM-05, CM-07, CM-08): register, list, edit, verify and remove models.

Registering never executes anything from the files. It validates the spec, requires the user's opt-in for code
that would run later (adapters and pickled checkpoints), then copies or links the files and pins their sha256.
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from sqlalchemy import Engine

from app.core.config import Settings
from app.core.db import get_engine, session_scope
from app.core.errors import ApiError
from app.core.ids import new_id
from app.core.timeutil import iso_z, utcnow
from app.services.models.catalog.models import ModelFile, ModelRecord
from app.services.models.custom import repository, resolver, storage, trust
from app.services.models.custom.inspection import EXECUTES_CODE, existing_path, sniff_or_raise
from app.services.models.custom.schemas import (
    ModelList,
    ModelOut,
    RegisterOut,
    RegisterRequest,
    VerifyRequest,
)
from app.services.models.custom.spec_yaml import SpecParseError, dump_spec, load_spec, spec_to_dict
from app.services.models.runtimes import controller as runtimes
from app.services.models.runtimes import hosts
from app.shared.model_spec import ModelSpec

log = logging.getLogger("annotationflow.custom_models")

BACKGROUND_COPY_BYTES = 200 * 1024 * 1024
ADAPTER_NAME = "adapter.py"
Executor = Callable[[Callable[[], None]], None]


def _thread_executor(work: Callable[[], None]) -> None:
    """Run a large copy in a daemon thread so the request returns at once."""
    threading.Thread(target=work, daemon=True, name="model-copy").start()


_executor: Executor = _thread_executor
_background_copy_bytes = BACKGROUND_COPY_BYTES


def set_copy_policy(executor: Executor | None = None, threshold_bytes: int = BACKGROUND_COPY_BYTES) -> None:
    """Replace how and when copies run in the background (tests); no arguments restores the defaults."""
    global _executor, _background_copy_bytes
    _executor = executor or _thread_executor
    _background_copy_bytes = threshold_bytes


def uploads_dir(settings: Settings) -> Path:
    """Staging folder of model files sent through the browser."""
    return settings.home / "uploads" / "models"


def validate_spec(data: dict[str, Any]) -> ModelSpec:
    """Validate spec JSON.

    Raises:
        ApiError: `422 spec_invalid` with `details.fields`.
    """
    try:
        return ModelSpec.model_validate(data)
    except ValidationError as error:
        fields = [{"field": ".".join(str(p) for p in e["loc"]), "message": e["msg"]} for e in error.errors()]
        raise ApiError("spec_invalid", "The model description is not valid.", 422, {"fields": fields}) from error


def parse_yaml(content: bytes) -> dict[str, Any]:
    """`POST /models/custom/spec/parse`: validate an uploaded `model.yaml`.

    Raises:
        ApiError: `422 spec_invalid` with `details.errors` as `{line, message}`.
    """
    try:
        spec = load_spec(content.decode("utf-8"))
    except UnicodeDecodeError as error:
        raise ApiError("spec_invalid", "The file is not UTF-8 text.", 422, {"errors": []}) from error
    except SpecParseError as error:
        raise ApiError("spec_invalid", "The model.yaml is not valid.", 422, {"errors": error.errors}) from error
    return spec_to_dict(spec)


def _require_free_name(engine: Engine, name: str, own_id: str | None = None) -> None:
    """Raise `409 name_taken` when another custom model has the name."""
    with session_scope(engine) as session:
        other = repository.get_by_name(session, name)
    if other is not None and other.id != own_id:
        raise ApiError("name_taken", f"You already have a model named '{name}'.", 409, {"name": name})


def _require_code_trust(spec: ModelSpec, confirmed: bool) -> None:
    """Pickled checkpoints and Keras files can run code when loaded: the user must say they trust them.

    Raises:
        ApiError: `400 code_not_trusted`.
    """
    if spec.format in EXECUTES_CODE and not confirmed:
        raise ApiError(
            "code_not_trusted",
            "Loading this model can run code stored in the file. Confirm that you trust where it came from.",
            400,
            {"format": spec.format},
        )


def _row(settings: Settings, engine: Engine, record: ModelRecord, reason: str | None) -> ModelOut:
    """Build the API view of one model row."""
    spec = resolver.spec_of(record) if record.spec_yaml else None
    status = None
    if record.runtime:
        status, _ = runtimes.status_of(settings, engine, record.runtime)
    return ModelOut(
        id=record.id,
        origin=record.origin,
        name=record.name,
        format=record.format,
        runtime=record.runtime,
        runtime_status=status,
        classes=json.loads(record.classes_json or "[]"),
        storage="link" if record.link_mode == "link" else "copy",
        state=record.state,
        state_reason=reason,
        path=record.path,
        size_bytes=record.size_bytes,
        has_adapter=bool(spec and spec.files.adapter),
        notes=spec.notes if spec else "",
        added_at=iso_z(record.added_at) or "",
        last_used_at=iso_z(record.last_used_at),
    )


def get(settings: Settings, engine: Engine, model_id: str) -> ModelOut:
    """`GET /models/{id}`.

    Raises:
        ApiError: `404 model_not_found`.
    """
    record, reason = resolver.refresh_state(settings, engine, model_id, full_hash=False)
    return _row(settings, engine, record, reason)


def list_installed(settings: Settings, engine: Engine) -> ModelList:
    """`GET /models/installed`: custom models, newest first, with a cheap check of their files."""
    with session_scope(engine) as session:
        ids = [record.id for record in repository.list_models(session, "custom")]
    return ModelList(items=[get(settings, engine, model_id) for model_id in ids])


def register(settings: Settings, engine: Engine, request: RegisterRequest) -> RegisterOut:
    """`POST /models/custom`: validate, check trust, then copy or link the files.

    Raises:
        ApiError: `404 path_not_found`, `415 format_unknown`, `422 spec_invalid`, `409 name_taken`,
            `400 adapter_not_trusted`, `400 code_not_trusted` or `400 link_not_possible`.
    """
    source = existing_path(request.path)
    data = dict(request.spec)
    files = {"model": source.name, "adapter": ADAPTER_NAME if data.get("format") == "torch_adapter" else None}
    data["files"] = files
    spec = validate_spec(data)
    found = sniff_or_raise(source, spec.format)
    if found.format != spec.format:
        message = f"These files are '{found.format}', not '{spec.format}'."
        raise ApiError("spec_invalid", message, 422, {"fields": [{"field": "format", "message": message}]})
    _require_free_name(engine, spec.name)
    _require_code_trust(spec, request.trust_code)

    staged = source.is_relative_to(uploads_dir(settings).resolve())
    if staged and request.link_mode == "link":
        raise ApiError("link_not_possible", "Uploaded files are temporary; copy them instead of linking.", 400)

    members = {"model": source}
    pinned: dict[str, str] = {}
    if spec.format == "torch_adapter":
        if not request.adapter_path:
            raise ApiError(
                "spec_invalid",
                "Pick the adapter.py of this model.",
                422,
                {"fields": [{"field": "adapter_path", "message": "required"}]},
            )
        adapter = existing_path(request.adapter_path)
        trust.adapter_summary(adapter)
        consent = request.adapter_trust.model_dump() if request.adapter_trust else None
        pinned["adapter"] = trust.require_trust(adapter, consent)
        members["adapter"] = adapter

    model_id = new_id("mdl")
    size = sum(storage.size_of(path) for path in members.values())
    record = ModelRecord(
        id=model_id,
        origin="custom",
        name=spec.name,
        runtime=spec.runtime,
        format=spec.format,
        task="detect",
        classes_json=json.dumps(spec.class_list),
        input_size=spec.input.size[0] if spec.input else None,
        spec_yaml=dump_spec(spec),
        link_mode=request.link_mode,
        path=str(source),
        state="copying",
        size_bytes=size,
        added_at=utcnow(),
    )
    with session_scope(engine) as session:
        repository.insert(session, record, [])

    def work() -> None:
        _install_files(settings, engine, model_id, request.link_mode, members, pinned, staged)

    background = request.link_mode == "copy" and size > _background_copy_bytes
    if background:

        def guarded() -> None:
            try:
                work()
            except Exception as error:  # the request is long gone; the model shows as missing
                log.error("copying model %s failed: %s", model_id, error)

        _executor(guarded)
    else:
        work()
    state = "copying" if background else "ready"
    return RegisterOut(model_id=model_id, state=state)


def _install_files(
    settings: Settings,
    engine: Engine,
    model_id: str,
    link_mode: str,
    members: dict[str, Path],
    pinned: dict[str, str],
    staged: bool,
) -> None:
    """Copy (or reference) the files, hash them and mark the model ready. A failed copy removes the model."""
    folder = storage.custom_dir(settings, model_id)
    try:
        with session_scope(engine) as session:
            record = repository.get(session, model_id)
            assert record is not None
            spec = resolver.spec_of(record)
        names: dict[str, str] = {}
        targets: dict[str, Path] = {}
        for role, source in members.items():
            if link_mode == "copy":
                names[role] = ADAPTER_NAME if role == "adapter" else source.name
                targets[role] = storage.copy_into(source, folder, names[role])
            else:
                names[role], targets[role] = str(source), source
        hashes = {role: storage.hash_path(path) for role, path in targets.items()}
        if "adapter" in pinned and hashes["adapter"] != pinned["adapter"]:
            raise ApiError("adapter_not_trusted", "The adapter changed while it was being added.", 400)
        spec.files.model = names["model"]
        spec.files.adapter = names.get("adapter")
        spec.files.sha256 = {names[role]: sha for role, sha in hashes.items()}
        sizes = {role: storage.size_of(path) for role, path in targets.items()}
        rows = [
            ModelFile(
                model_id=model_id,
                rel_path=names[role],
                sha256=hashes[role],
                size_bytes=sizes[role],
                verified_at=utcnow(),
            )
            for role in targets
        ]
        if link_mode == "copy":
            storage.write_manifest(folder, {names[role]: (hashes[role], sizes[role]) for role in targets})
        with session_scope(engine) as session:
            record = repository.get(session, model_id)
            if record is None:  # removed while copying
                shutil.rmtree(folder, ignore_errors=True)
                return
            record.spec_yaml = dump_spec(spec)
            record.path = str(targets["model"])
            record.state = "ready"
            session.add(record)
            repository.replace_files(session, model_id, rows)
    except BaseException:
        with session_scope(engine) as session:
            repository.delete_model(session, model_id)
        shutil.rmtree(folder, ignore_errors=True)
        raise
    if staged:
        for source in members.values():
            if source.is_relative_to(uploads_dir(settings).resolve()):
                shutil.rmtree(source.parent, ignore_errors=True)


def get_spec(settings: Settings, engine: Engine, model_id: str) -> dict[str, Any]:
    """`GET /models/custom/{id}/spec`."""
    record, _ = resolver.refresh_state(settings, engine, model_id, full_hash=False)
    return spec_to_dict(resolver.spec_of(record))


def put_spec(settings: Settings, engine: Engine, model_id: str, data: dict[str, Any]) -> dict[str, Any]:
    """`PUT /models/custom/{id}/spec`: replace everything but the files and the format.

    Raises:
        ApiError: `404 model_not_found`, `409 model_not_ready`, `409 name_taken` or `422 spec_invalid`.
    """
    record, _ = resolver.refresh_state(settings, engine, model_id, full_hash=False)
    if record.state == "copying":
        raise ApiError("model_not_ready", "Wait until the copy has finished.", 409)
    old = resolver.spec_of(record)
    spec = validate_spec({**data, "files": old.files.model_dump(mode="json")})
    if spec.format != old.format:
        message = "The format cannot change; add the model again."
        raise ApiError("spec_invalid", message, 422, {"fields": [{"field": "format", "message": message}]})
    _require_free_name(engine, spec.name, model_id)
    with session_scope(engine) as session:
        stored = repository.get(session, model_id)
        assert stored is not None
        stored.name = spec.name
        stored.classes_json = json.dumps(spec.class_list)
        stored.input_size = spec.input.size[0] if spec.input else None
        stored.spec_yaml = dump_spec(spec)
        session.add(stored)
    return spec_to_dict(spec)


def export_yaml(settings: Settings, engine: Engine, model_id: str) -> tuple[str, str]:
    """`GET /models/custom/{id}/model.yaml`: `(download name, yaml text)` with paths relative to the file."""
    record, _ = resolver.refresh_state(settings, engine, model_id, full_hash=False)
    spec = resolver.spec_of(record)
    spec.files.sha256 = {Path(name).name: sha for name, sha in spec.files.sha256.items()}
    spec.files.model = Path(spec.files.model).name
    spec.files.adapter = Path(spec.files.adapter).name if spec.files.adapter else None
    safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in record.name).strip("-") or "model"
    return f"{safe}.model.yaml", dump_spec(spec)


def verify(settings: Settings, engine: Engine, model_id: str, request: VerifyRequest) -> ModelOut:
    """`POST /models/{id}/verify`: re-hash the files and, if the user accepts the changes, pin the new hashes.

    Raises:
        ApiError: `404 model_not_found`, `400 adapter_not_trusted` or `400 code_not_trusted`.
    """
    record, reason = resolver.refresh_state(settings, engine, model_id, full_hash=True)
    if record.state != "broken" or not request.accept_changes:
        return _row(settings, engine, record, reason)
    spec = resolver.spec_of(record)
    _require_code_trust(spec, request.trust_code)
    folder = resolver.base_dir(settings, record)
    names = [name for name in (spec.files.model, spec.files.adapter) if name]
    hashes = {name: storage.hash_path(storage.resolve_member(folder, name)) for name in names}
    if spec.files.adapter and hashes[spec.files.adapter] != spec.files.sha256.get(spec.files.adapter):
        consent = request.adapter_trust.model_dump() if request.adapter_trust else None
        hashes[spec.files.adapter] = trust.require_trust(storage.resolve_member(folder, spec.files.adapter), consent)
    spec.files.sha256 = hashes
    rows = [
        ModelFile(
            model_id=model_id,
            rel_path=name,
            sha256=sha,
            size_bytes=storage.size_of(storage.resolve_member(folder, name)),
            verified_at=utcnow(),
        )
        for name, sha in hashes.items()
    ]
    with session_scope(engine) as session:
        stored = repository.get(session, model_id)
        assert stored is not None
        stored.spec_yaml = dump_spec(spec)
        stored.state = "ready"
        stored.size_bytes = sum(row.size_bytes or 0 for row in rows)
        session.add(stored)
        repository.replace_files(session, model_id, rows)
    return get(settings, engine, model_id)


def adapter_of(settings: Settings, engine: Engine, model_id: str) -> dict[str, object]:
    """What the trust dialog shows about the current adapter of a registered model.

    Raises:
        ApiError: `404 model_not_found` or `404 path_not_found` (no adapter).
    """
    record, _ = resolver.refresh_state(settings, engine, model_id, full_hash=False)
    spec = resolver.spec_of(record)
    if not spec.files.adapter:
        raise ApiError("path_not_found", "This model has no adapter.", 404)
    return trust.adapter_summary(storage.resolve_member(resolver.base_dir(settings, record), spec.files.adapter))


def remove(settings: Settings, engine: Engine, model_id: str) -> None:
    """`DELETE /models/{id}`: unload its hosts, forget the model and delete the copy. Linked files stay.

    Raises:
        ApiError: `404 model_not_found`.
    """
    resolver.refresh_state(settings, engine, model_id, full_hash=False)
    for host in hosts.list_hosts(settings):
        if host["model_id"] == model_id:
            hosts.stop_host(settings, host["host_id"])
    with session_scope(engine) as session:
        repository.delete_model(session, model_id)
    shutil.rmtree(storage.custom_dir(settings, model_id), ignore_errors=True)


class ModelsAdapter:
    """`ModelsPort`: lets the jobs service reject a model that cannot run before the job is queued."""

    def check_ref(self, settings: Settings, model_ref: str) -> None:
        """Raise the `ApiError` of `resolver.resolve` when the reference cannot run."""
        resolver.resolve(settings, get_engine(settings), model_ref)
