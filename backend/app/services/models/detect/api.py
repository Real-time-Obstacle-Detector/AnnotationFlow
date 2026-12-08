"""HTTP routes of one-image detection: `POST /detect/preview` and `POST /models/{id}/test`."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ValidationError
from sqlalchemy import Engine
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from app.core.config import Settings, get_settings
from app.core.db import get_engine_dependency, session_scope
from app.core.errors import ApiError, error_responses
from app.core.preprocess import ImageRef, resolve_image
from app.services.models.cache.installed import CATALOG_PREFIX
from app.services.models.catalog.models import ModelRecord
from app.services.models.custom.resolver import CUSTOM_PREFIX
from app.services.models.detect.preview import run_preview
from app.services.models.detect.schemas import DetectOneOut, DetectOneParams, DetectOneRequest, ModelTestRequest

router = APIRouter(tags=["detect"])


def _json_schema() -> dict[str, object]:
    """Schema of the JSON body; nested models point at the OpenAPI components that `/detect/preview` registers."""
    schema = ModelTestRequest.model_json_schema(ref_template="#/components/schemas/{model}")
    schema.pop("$defs", None)
    return schema


@router.post(
    "/detect/preview",
    response_model=DetectOneOut,
    summary="Run a model source on one image",
    description="Works with `roboflow:default` (uploads the image to Roboflow), `custom:<id>` and `catalog:<id>`.",
    responses=error_responses(400, 404, 409, 422, 500),
)
def detect_preview(
    body: DetectOneRequest, engine: Engine = Depends(get_engine_dependency), settings: Settings = Depends(get_settings)
) -> DetectOneOut:
    """Detect on one import image."""
    path = resolve_image(settings, body.image)
    return run_preview(settings, engine, body.model_ref, path, body.params)


def _ref_of(engine: Engine, model_id: str) -> str:
    """The model reference of an installed model id."""
    with session_scope(engine) as session:
        record = session.get(ModelRecord, model_id)
    if record is not None and record.origin == "catalog":
        return f"{CATALOG_PREFIX}{record.catalog_id}"
    return f"{CUSTOM_PREFIX}{model_id}"


def _validated[M: BaseModel](model: type[M], raw: object) -> M:
    """Validate a request part, answering with the standard validation error."""
    try:
        return model.model_validate(raw)
    except ValidationError as error:
        fields = [{"field": ".".join(str(p) for p in e["loc"]), "message": e["msg"]} for e in error.errors()]
        raise ApiError("validation_error", "The request is not valid.", 422, {"fields": fields}) from error


def _json(raw: str | bytes) -> object:
    """Parse JSON text of a request."""
    try:
        return json.loads(raw or "{}")
    except ValueError as error:
        raise ApiError("validation_error", "The body is not valid JSON.", 422, {"fields": []}) from error


@router.post(
    "/models/{model_id}/test",
    response_model=DetectOneOut,
    summary="Try a registered model on one image",
    description="Send JSON with an import image, or multipart with a `file` and optional `params` (JSON text).",
    responses=error_responses(404, 409, 422, 500),
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {"schema": _json_schema()},
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["file"],
                        "properties": {"file": {"type": "string", "format": "binary"}, "params": {"type": "string"}},
                    }
                },
            },
        }
    },
)
async def test_model(
    model_id: str,
    request: Request,
    engine: Engine = Depends(get_engine_dependency),
    settings: Settings = Depends(get_settings),
) -> DetectOneOut:
    """Detect on an import image or an uploaded one."""
    model_ref = _ref_of(engine, model_id)
    if not request.headers.get("content-type", "").startswith("multipart/form-data"):
        body = _validated(ModelTestRequest, _json(await request.body()))
        path = resolve_image(settings, ImageRef(import_id=body.import_id, file_id=body.file_id))
        return await run_in_threadpool(run_preview, settings, engine, model_ref, path, body.params)
    form = await request.form()
    upload = form.get("file")
    if not isinstance(upload, UploadFile):
        raise ApiError("validation_error", "Send the image in the `file` field.", 422, {"fields": []})
    params = _validated(DetectOneParams, _json(str(form.get("params") or "{}")))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / (Path(upload.filename or "image").name or "image")
        with path.open("wb") as handle:
            shutil.copyfileobj(upload.file, handle)
        return await run_in_threadpool(run_preview, settings, engine, model_ref, path, params)
