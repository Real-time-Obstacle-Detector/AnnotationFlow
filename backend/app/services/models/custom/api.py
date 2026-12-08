"""HTTP routes of custom models (CM-07): folder listing, inspect, upload, register, spec, verify and remove."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Response, UploadFile
from sqlalchemy import Engine

from app.core.config import Settings, get_settings
from app.core.db import get_engine_dependency, session_scope
from app.core.errors import ApiError, error_responses
from app.core.ports import jobs_port
from app.services.models.cache import installed, store
from app.services.models.catalog.models import ModelRecord
from app.services.models.custom import controller, fs, inspection
from app.services.models.custom.schemas import (
    AdapterSummary,
    FsListing,
    InspectOut,
    InspectRequest,
    ModelList,
    ModelOut,
    ModelUploadOut,
    RegisterOut,
    RegisterRequest,
    SpecBody,
    SpecParseOut,
    VerifyRequest,
)

router = APIRouter(tags=["models"])

MAX_SPEC_BYTES = 1024 * 1024


def _catalog_record(engine: Engine, model_id: str) -> ModelRecord | None:
    """The row of a downloaded catalog model, or `None` for other ids."""
    with session_scope(engine) as session:
        record = session.get(ModelRecord, model_id)
    return record if record is not None and record.origin == "catalog" else None


@router.get(
    "/fs/list",
    response_model=FsListing,
    summary="List a folder for the model picker",
    description="Read-only listing limited to the user's home, mounted volumes and the app home.",
    responses=error_responses(403, 404, 422),
)
def list_folder(path: str | None = None, settings: Settings = Depends(get_settings)) -> FsListing:
    """List one folder."""
    return FsListing.model_validate(fs.list_directory(settings, path))


@router.post(
    "/models/custom/inspect",
    response_model=InspectOut,
    summary="Detect a model's format and suggest a spec",
    description="Nothing from the file is executed unless `deep` is true, which means the user agreed to load it.",
    responses=error_responses(404, 415, 422),
)
def inspect_model(
    body: InspectRequest, engine: Engine = Depends(get_engine_dependency), settings: Settings = Depends(get_settings)
) -> InspectOut:
    """Inspect a path."""
    return inspection.inspect(settings, engine, body)


@router.post(
    "/models/custom/upload",
    status_code=201,
    response_model=ModelUploadOut,
    summary="Upload a model file from the browser",
    description="Browsers cannot pass real paths, so a dropped file is staged in the app home and then registered "
    "in copy mode.",
    responses=error_responses(422),
)
def upload_model(file: UploadFile = File(...), settings: Settings = Depends(get_settings)) -> ModelUploadOut:
    """Stage one file and return its path."""
    name = Path(file.filename or "").name
    if not name or name.startswith("."):
        raise ApiError("filename_invalid", "The upload needs a plain file name.", 422)
    folder = controller.uploads_dir(settings) / uuid.uuid4().hex[:12]
    folder.mkdir(parents=True)
    target = folder / name
    with target.open("wb") as handle:
        shutil.copyfileobj(file.file, handle, 1 << 20)
    return ModelUploadOut(path=str(target), size_bytes=target.stat().st_size)


@router.post(
    "/models/custom/spec/parse",
    response_model=SpecParseOut,
    summary="Validate an uploaded model.yaml",
    description="Errors list the yaml line of each problem.",
    responses=error_responses(422),
)
def parse_spec(file: UploadFile = File(...)) -> SpecParseOut:
    """Parse a model.yaml."""
    content = file.file.read(MAX_SPEC_BYTES + 1)
    if len(content) > MAX_SPEC_BYTES:
        raise ApiError("spec_invalid", "The file is too large for a model.yaml.", 422, {"errors": []})
    return SpecParseOut(spec=controller.parse_yaml(content))


@router.post(
    "/models/custom",
    status_code=201,
    response_model=RegisterOut,
    summary="Register your own model",
    description="Copies or links the files and pins their sha256. Adapters and pickled checkpoints need an explicit "
    "opt-in. Copies over 200 MB answer 202 and finish in the background (state `copying`).",
    responses={202: {"model": RegisterOut}, **error_responses(400, 404, 409, 415, 422)},
)
def register_model(
    body: RegisterRequest,
    response: Response,
    engine: Engine = Depends(get_engine_dependency),
    settings: Settings = Depends(get_settings),
) -> RegisterOut:
    """Register a model."""
    result = controller.register(settings, engine, body)
    if result.state == "copying":
        response.status_code = 202
    return result


@router.get(
    "/models/custom/{model_id}/spec",
    response_model=SpecBody,
    summary="Read a model's spec",
    responses=error_responses(404),
)
def read_spec(
    model_id: str, engine: Engine = Depends(get_engine_dependency), settings: Settings = Depends(get_settings)
) -> SpecBody:
    """Return the spec."""
    return SpecBody(spec=controller.get_spec(settings, engine, model_id))


@router.put(
    "/models/custom/{model_id}/spec",
    response_model=SpecBody,
    summary="Replace a model's spec",
    description="Name, classes, input, output and defaults can change; the files and the format cannot.",
    responses=error_responses(404, 409, 422),
)
def replace_spec(
    model_id: str,
    body: SpecBody,
    engine: Engine = Depends(get_engine_dependency),
    settings: Settings = Depends(get_settings),
) -> SpecBody:
    """Replace the spec."""
    return SpecBody(spec=controller.put_spec(settings, engine, model_id, body.spec))


@router.get(
    "/models/custom/{model_id}/model.yaml",
    summary="Export a model's spec as model.yaml",
    response_class=Response,
    responses={200: {"content": {"text/yaml": {}}}, **error_responses(404)},
)
def export_spec(
    model_id: str, engine: Engine = Depends(get_engine_dependency), settings: Settings = Depends(get_settings)
) -> Response:
    """Download the yaml."""
    name, text = controller.export_yaml(settings, engine, model_id)
    return Response(text, media_type="text/yaml", headers={"Content-Disposition": f'attachment; filename="{name}"'})


@router.get(
    "/models/custom/{model_id}/adapter",
    response_model=AdapterSummary,
    summary="Show the adapter code of a model",
    description="Hash and first 40 lines, for re-confirming a changed adapter.",
    responses=error_responses(404, 422),
)
def read_adapter(
    model_id: str, engine: Engine = Depends(get_engine_dependency), settings: Settings = Depends(get_settings)
) -> AdapterSummary:
    """Return the adapter summary."""
    return AdapterSummary.model_validate(controller.adapter_of(settings, engine, model_id))


@router.get("/models/installed", response_model=ModelList, summary="List your registered models")
def list_installed(
    engine: Engine = Depends(get_engine_dependency), settings: Settings = Depends(get_settings)
) -> ModelList:
    """List models."""
    with session_scope(engine) as session:
        downloaded = store.catalog_rows(session)
    items = controller.list_installed(settings, engine).items
    return ModelList(items=[*items, *(installed.to_out(settings, engine, record) for record in downloaded)])


@router.get("/models/{model_id}", response_model=ModelOut, summary="Read one model", responses=error_responses(404))
def read_model(
    model_id: str, engine: Engine = Depends(get_engine_dependency), settings: Settings = Depends(get_settings)
) -> ModelOut:
    """Return one model."""
    record = _catalog_record(engine, model_id)
    if record is not None:
        return installed.to_out(settings, engine, record)
    return controller.get(settings, engine, model_id)


@router.delete(
    "/models/{model_id}",
    status_code=204,
    summary="Remove a model",
    description="Deletes the copy made by the app. Linked original files are never touched.",
    responses=error_responses(404, 409),
)
def delete_model(
    model_id: str, engine: Engine = Depends(get_engine_dependency), settings: Settings = Depends(get_settings)
) -> None:
    """Remove a model."""
    record = _catalog_record(engine, model_id)
    reference = f"catalog:{record.catalog_id}" if record is not None else f"custom:{model_id}"
    if reference in jobs_port().models_in_use(settings):
        raise ApiError("model_in_use", "A queued or running job uses this model.", 409, {"model_ref": reference})
    if record is not None:
        installed.remove(settings, engine, record)
    else:
        controller.remove(settings, engine, model_id)


@router.post(
    "/models/{model_id}/verify",
    response_model=ModelOut,
    summary="Re-hash a model's files",
    description="With `accept_changes` the new hashes are pinned, after the same opt-ins as registration.",
    responses=error_responses(400, 404),
)
def verify_model(
    model_id: str,
    body: VerifyRequest | None = None,
    engine: Engine = Depends(get_engine_dependency),
    settings: Settings = Depends(get_settings),
) -> ModelOut:
    """Verify a model."""
    record = _catalog_record(engine, model_id)
    if record is not None:
        installed.refresh(settings, engine, record, full_hash=True)
        return installed.to_out(settings, engine, record)
    return controller.verify(settings, engine, model_id, body or VerifyRequest())
