"""HTTP routes of the imports service under `/api/v1/imports`. No business logic lives here."""

from __future__ import annotations

import json
import shutil
from collections.abc import AsyncIterable
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Header, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, ValidationError
from sqlalchemy import Engine
from sqlmodel import Session
from starlette.datastructures import UploadFile as StarletteUploadFile

from app.core.config import Settings, get_settings
from app.core.db import get_engine_dependency, get_session
from app.core.errors import ApiError, error_responses
from app.core.pagination import Page
from app.core.sse import stream_job_events
from app.services.imports import controller, runner
from app.services.imports.schemas import (
    ArchiveIn,
    FolderIn,
    GdriveIn,
    ImportAccepted,
    ImportFileOut,
    ImportOut,
    UploadOut,
    VideoIn,
)

router = APIRouter(prefix="/imports", tags=["imports"])

_MULTIPART_OR_JSON = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "properties": {"file": {"type": "string", "format": "binary"}},
                }
            },
            "application/json": {"schema": {"type": "object"}},
        },
    }
}


async def _read_request[M: BaseModel](request: Request, model: type[M]) -> tuple[M, StarletteUploadFile | None]:
    """Read a JSON body or a multipart form into `model`, returning the optional `file` part.

    Raises:
        ApiError: `422 validation_error` when the fields are not valid.
    """
    upload: StarletteUploadFile | None = None
    data: dict[str, Any]
    if request.headers.get("content-type", "").startswith("multipart/form-data"):
        form = await request.form()
        data = {}
        for key, value in form.multi_items():
            if isinstance(value, StarletteUploadFile):
                if key == "file":
                    upload = value
            elif value != "":
                data[key] = value
    else:
        try:
            payload = await request.json()
        except json.JSONDecodeError as error:
            raise ApiError("validation_error", "The request body is not valid JSON.", 422) from error
        data = payload if isinstance(payload, dict) else {}
    try:
        return model.model_validate(data), upload
    except ValidationError as error:
        fields = [{"field": ".".join(str(p) for p in item["loc"]), "message": item["msg"]} for item in error.errors()]
        raise ApiError("validation_error", "The request is not valid.", 422, {"fields": fields}) from error


def _save_upload(upload: StarletteUploadFile, destination: Path) -> None:
    """Stream an uploaded file to disk."""
    with destination.open("wb") as handle:
        shutil.copyfileobj(upload.file, handle)


def _run_in_background(
    accepted: ImportAccepted, settings: Settings, background: BackgroundTasks, response: Response
) -> ImportAccepted:
    """Set status 202 and, with `INLINE_WORKER`, run the task after the response (dev and tests)."""
    response.status_code = 202
    if settings.inline_worker:
        background.add_task(runner.run_import, settings, accepted.import_id)
    return accepted


@router.post(
    "/upload",
    status_code=201,
    response_model=UploadOut,
    summary="Upload image files",
    description="Multipart form with `files` (one or more images), optional `import_id` to append to an existing "
    "upload import, and `name`. Files that are not supported images are listed in `skipped`.",
    responses=error_responses(404, 409, 413, 422),
)
async def upload_files(
    request: Request,
    files: list[UploadFile] = File(...),
    import_id: str | None = Form(None),
    name: str | None = Form(None),
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> UploadOut:
    """Store uploaded images in a new or an existing upload import."""
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > settings.import_max_request_bytes:
        raise ApiError("payload_too_large", "Send the files in smaller requests (2 GB per request).", 413)
    return controller.upload(session, settings, [(item.filename, item.file) for item in files], import_id, name)


@router.post(
    "/folder",
    status_code=202,
    response_model=ImportAccepted,
    summary="Import a local folder",
    description="Copies (default) or references the images of a folder, recursively. Reference imports of up to "
    "500 images finish at once (201); everything else is queued (202): follow `GET /imports/{id}/events`.",
    responses={201: {"model": ImportAccepted, "description": "Finished at once"}, **error_responses(403, 404, 422)},
)
def import_folder(
    request: FolderIn,
    response: Response,
    background: BackgroundTasks,
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> ImportAccepted:
    """Import a folder on this machine."""
    accepted, queued = controller.create_folder(session, settings, request)
    if not queued:
        response.status_code = 201
        return accepted
    session.commit()
    return _run_in_background(accepted, settings, background, response)


@router.post(
    "/archive",
    status_code=202,
    response_model=ImportAccepted,
    summary="Import a ZIP or TAR archive",
    description="Multipart `file`, or JSON `{path}` for a local archive. The archive is checked for path "
    "traversal, links and size limits before it is queued, then extracted safely by the worker.",
    responses=error_responses(404, 415, 422),
    openapi_extra=_MULTIPART_OR_JSON,
)
async def import_archive(
    request: Request,
    response: Response,
    background: BackgroundTasks,
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> ImportAccepted:
    """Import images from an archive."""
    body, upload = await _read_request(request, ArchiveIn)
    if upload is not None:
        import_id, target = controller.prepare_download_target(settings, upload.filename)
        _save_upload(upload, target)
        try:
            accepted = controller.create_archive(session, settings, target, True, body.name, import_id)
        except ApiError:
            shutil.rmtree(settings.imports_dir / import_id, ignore_errors=True)
            raise
    elif body.path:
        accepted = controller.create_archive(session, settings, Path(body.path).expanduser(), False, body.name)
    else:
        raise ApiError("validation_error", "Send a `file` upload or a `path`.", 422)
    session.commit()
    return _run_in_background(accepted, settings, background, response)


@router.post(
    "/gdrive",
    status_code=202,
    response_model=ImportAccepted,
    summary="Import a public Google Drive link",
    description="File or folder shared as 'Anyone with the link'. Downloaded with gdown (resumable), extracted if it "
    "is an archive, then ingested. Failures such as `gdrive_not_public`, `gdrive_folder_too_large` and "
    "`gdrive_unreachable` appear as the import's `error`.",
    responses=error_responses(400),
)
def import_gdrive(
    request: GdriveIn,
    response: Response,
    background: BackgroundTasks,
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> ImportAccepted:
    """Import from Google Drive."""
    accepted = controller.create_gdrive(session, settings, request)
    session.commit()
    return _run_in_background(accepted, settings, background, response)


@router.post(
    "/video",
    status_code=202,
    response_model=ImportAccepted,
    summary="Import frames of a video",
    description="Multipart `file` or `path`, plus `every_n` or `frames_per_second`, `max_frames` and "
    "`dedupe_threshold`. Frames of one video share a group so the split keeps them together.",
    responses=error_responses(404, 415, 422),
    openapi_extra=_MULTIPART_OR_JSON,
)
async def import_video(
    request: Request,
    response: Response,
    background: BackgroundTasks,
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> ImportAccepted:
    """Extract frames from a video."""
    options, upload = await _read_request(request, VideoIn)
    if upload is not None:
        import_id, target = controller.prepare_download_target(settings, upload.filename)
        _save_upload(upload, target)
        try:
            accepted = controller.create_video(session, settings, target, True, options, import_id)
        except ApiError:
            shutil.rmtree(settings.imports_dir / import_id, ignore_errors=True)
            raise
    elif options.path:
        accepted = controller.create_video(session, settings, Path(options.path).expanduser(), False, options)
    else:
        raise ApiError("validation_error", "Send a `file` upload or a `path`.", 422)
    session.commit()
    return _run_in_background(accepted, settings, background, response)


@router.get("", response_model=Page[ImportOut], summary="List imports", description="Newest first.")
def list_imports(
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    session: Session = Depends(get_session),
) -> Page[ImportOut]:
    """List imports."""
    return controller.list_page(session, page, page_size)


@router.get(
    "/{import_id}",
    response_model=ImportOut,
    summary="Get an import",
    description="Status, counts and the import report (skipped by reason, exact duplicates, sources, groups).",
    responses=error_responses(404),
)
def get_import(import_id: str, session: Session = Depends(get_session)) -> ImportOut:
    """Return one import."""
    return controller.get(session, import_id)


@router.get(
    "/{import_id}/files",
    response_model=Page[ImportFileOut],
    summary="List the files of an import",
    description="Paged, with an optional case-insensitive name filter `q` and a thumbnail URL per file.",
    responses=error_responses(404),
)
def list_import_files(
    import_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    q: str | None = None,
    session: Session = Depends(get_session),
) -> Page[ImportFileOut]:
    """List files with thumbnails."""
    return controller.files_page(session, import_id, page, page_size, q)


@router.get(
    "/{import_id}/files/{file_id}/thumb",
    response_class=FileResponse,
    summary="Get a thumbnail",
    description="A 256 px WebP thumbnail of one image, created on first request.",
    responses={200: {"content": {"image/webp": {}}, "description": "WebP image"}, **error_responses(404)},
)
def get_thumbnail(import_id: str, file_id: str, session: Session = Depends(get_session)) -> FileResponse:
    """Return a thumbnail."""
    return FileResponse(controller.thumbnail_path(session, import_id, file_id), media_type="image/webp")


def _require_existing_import(import_id: str, session: Session = Depends(get_session)) -> str:
    """Dependency: 404 before the stream starts when the import does not exist."""
    controller.require_import(session, import_id)
    return import_id


@router.get(
    "/{import_id}/events",
    response_class=EventSourceResponse,
    summary="Stream import events (SSE)",
    description="Events: `import_status`, `progress`, `log`, `log_dropped`, `end`. Supports `Last-Event-ID`.",
    responses=error_responses(404),
)
async def import_events(
    import_id: Annotated[str, Depends(_require_existing_import)],
    engine: Engine = Depends(get_engine_dependency),
    last_event_id: Annotated[str | None, Header()] = None,
) -> AsyncIterable[ServerSentEvent]:
    """Stream the events of one import."""
    async for event in stream_job_events(
        engine, import_id, last_event_id, lambda: controller.event_terminal(engine, import_id)
    ):
        yield event


@router.delete(
    "/{import_id}",
    status_code=204,
    summary="Delete an import",
    description="Removes the import and its files. Refused while a job uses it.",
    responses=error_responses(404, 409),
)
def delete_import(import_id: str, session: Session = Depends(get_session)) -> None:
    """Delete an import."""
    controller.delete(session, import_id)
