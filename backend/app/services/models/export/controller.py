"""Optional ONNX export (D19, WR-18): run the export in the model's runtime and add the result to "My models".

Supported: closed-set Ultralytics checkpoints and the sigmoid DETR family from Transformers (RT-DETR, D-FINE).
The original files are never changed.
"""

from __future__ import annotations

import logging
import shutil
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sqlalchemy import Engine

from app.core.config import Settings
from app.core.db import session_scope
from app.core.errors import ApiError
from app.core.ids import new_id
from app.core.logging import redact
from app.services.models.cache import installed
from app.services.models.catalog import loader
from app.services.models.catalog.models import ModelRecord
from app.services.models.custom import controller as custom
from app.services.models.custom import inspection, repository
from app.services.models.custom.resolver import CUSTOM_PREFIX, ResolvedModel
from app.services.models.custom.schemas import InspectRequest, RegisterRequest
from app.services.models.detect import refs
from app.services.models.export.schemas import ExportRequest, ExportStarted, ExportStatus
from app.services.models.runtimes import paths
from app.services.models.runtimes.host_client import HostError, RuntimeHostClient
from app.services.models.runtimes.installer import refresh_host_code
from app.services.models.runtimes.launcher import launch_for

log = logging.getLogger("annotationflow.export")
EXPORTABLE = ("ultralytics_pt", "hf_detector")
Executor = Callable[[Callable[[], None]], None]

_exports: dict[str, ExportStatus] = {}


def _thread_executor(work: Callable[[], None]) -> None:
    threading.Thread(target=work, daemon=True, name="onnx-export").start()


_executor: Executor = _thread_executor


def set_executor(executor: Executor | None) -> None:
    """Replace how export work is started (tests run it inline)."""
    global _executor
    _executor = executor or _thread_executor


def _source_ref(engine: Engine, model_id: str) -> tuple[str, str]:
    """`(model_ref, licence note)` of an installed model.

    Raises:
        ApiError: `404 model_not_found` or `422 export_not_supported`.
    """
    with session_scope(engine) as session:
        record = session.get(ModelRecord, model_id)
    if record is None:
        raise ApiError("model_not_found", f"Model '{model_id}' was not found.", 404)
    entry = loader.find(str(record.catalog_id)) if record.origin == "catalog" else None
    if record.format not in EXPORTABLE or (entry is not None and entry.task != "detect"):
        raise ApiError("export_not_supported", "This kind of model cannot be exported to ONNX.", 422)
    if entry is not None:
        note = f"Exported from {entry.name}. The {entry.license.spdx} licence of that model applies."
        return f"{installed.CATALOG_PREFIX}{entry.id}", note
    return f"{CUSTOM_PREFIX}{model_id}", f"Exported from {record.name}."


def _free_name(engine: Engine, wanted: str) -> str:
    with session_scope(engine) as session:
        name, number = wanted, 2
        while repository.get_by_name(session, name) is not None:
            name, number = f"{wanted} {number}", number + 1
    return name


def _unique(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    result = []
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        result.append(name if seen[name] == 1 else f"{name} {seen[name]}")
    return result


def _run(
    settings: Settings, engine: Engine, model: ResolvedModel, request: ExportRequest, staging: Path
) -> tuple[Path, dict[str, Any], list[str]]:
    """Export in a fresh host; returns the file, the spec blocks it needs and the class names."""
    refresh_host_code(paths.code_dir(settings, model.runtime))
    client = RuntimeHostClient(launch_for(settings, model.runtime))
    try:
        client.start()
        info = client.load(model.payload, "cpu")
        reply = client.request("export_onnx", out_path=str(staging), opset=request.opset, imgsz=request.imgsz)
    finally:
        client.stop()
    return Path(reply["path"]), dict(reply.get("spec") or {}), [str(c) for c in info["classes"]]


def _work(
    settings: Settings, engine: Engine, export_id: str, model: ResolvedModel, request: ExportRequest, note: str
) -> None:
    staging = custom.uploads_dir(settings) / export_id
    try:
        staging.mkdir(parents=True, exist_ok=True)
        path, blocks, classes = _run(settings, engine, model, request, staging)
        if blocks:
            spec: dict[str, Any] = {"format": "onnx", "classes": _unique(classes), **blocks}
        else:  # the file describes itself (Ultralytics metadata)
            spec = dict(inspection.inspect(settings, engine, InspectRequest(path=str(path))).suggested_spec)
            spec["classes"] = spec.get("classes") or _unique(classes)
        spec.update(name=_free_name(engine, f"{model.name} (ONNX)"), notes=note)
        done = custom.register(settings, engine, RegisterRequest(path=str(path), spec=spec, link_mode="copy"))
        _exports[export_id] = ExportStatus(export_id=export_id, status="completed", model_id=done.model_id)
    except (HostError, ApiError, OSError, ValueError) as error:
        message = redact(getattr(error, "message", str(error)))
        log.warning("export %s failed: %s", export_id, message)
        _exports[export_id] = ExportStatus(export_id=export_id, status="failed", error=message)
    except Exception as error:  # the request is long gone: record it
        log.error("export %s failed: %s", export_id, redact(f"{type(error).__name__}: {error}"))
        _exports[export_id] = ExportStatus(export_id=export_id, status="failed", error="The export failed.")
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def start(settings: Settings, engine: Engine, model_id: str, request: ExportRequest) -> ExportStarted:
    """`POST /models/{id}/export-onnx`.

    Raises:
        ApiError: `404 model_not_found`, `409 model_not_ready`, `409 runtime_missing` or `422 export_not_supported`.
    """
    model_ref, note = _source_ref(engine, model_id)
    model = refs.resolve(settings, engine, model_ref)
    export_id = new_id("exp")
    _exports[export_id] = ExportStatus(export_id=export_id, status="running")
    _executor(lambda: _work(settings, engine, export_id, model, request, note))
    return ExportStarted(export_id=export_id)


def status(export_id: str) -> ExportStatus:
    """`GET /models/exports/{id}` (kept until the app restarts).

    Raises:
        ApiError: `404 export_not_found`.
    """
    if export_id not in _exports:
        raise ApiError("export_not_found", f"Export '{export_id}' was not found.", 404)
    return _exports[export_id]
