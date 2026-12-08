"""Use cases of the imports service and its `ImportsPort` implementation.

Uploads are stored at once. Folder, archive, Google Drive and video imports are
validated here (cheap checks that give the user an immediate error) and then
queued as a row with `task_json`; the worker process runs them (see `runner.py`).
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterable
from pathlib import Path
from typing import Any, BinaryIO

from sqlalchemy import Engine
from sqlmodel import Session

from app.core.config import Settings
from app.core.db import get_engine, session_scope
from app.core.errors import ApiError
from app.core.ids import new_id
from app.core.pagination import Page, make_page
from app.core.ports import ImportInfo
from app.core.timeutil import iso_z
from app.services.imports import repository, runner, service
from app.services.imports.engine import archive as archive_engine
from app.services.imports.engine import folder as folder_engine
from app.services.imports.engine import gdrive as gdrive_engine
from app.services.imports.engine import thumbs
from app.services.imports.engine import video as video_engine
from app.services.imports.models import ImportRecord
from app.services.imports.schemas import (
    FolderIn,
    GdriveIn,
    ImportAccepted,
    ImportErrorOut,
    ImportFileOut,
    ImportOut,
    ImportReport,
    SkippedFile,
    UploadOut,
    VideoIn,
    VideoInfoOut,
)

SYNC_FOLDER_LIMIT = 500


def register_upload(
    session: Session,
    settings: Settings,
    files: Iterable[tuple[str | None, BinaryIO]],
    label: str = "upload",
) -> ImportRecord:
    """Store uploaded files and create a ready `upload` import row (v0.1 behaviour, nothing filtered)."""
    import_id = new_id("imp")
    import_dir = settings.imports_dir / import_id
    names, total, _skipped = service.store_files(import_dir, files)
    record = ImportRecord(
        id=import_id,
        kind="upload",
        source_label=label,
        name=label,
        status="ready",
        file_count=len(names),
        bytes=total,
        dir=str(import_dir),
        report_json=json.dumps(service.build_report(import_dir)),
    )
    return repository.insert_import(session, record)


def to_out(record: ImportRecord) -> ImportOut:
    """Convert a row to the API shape."""
    report = ImportReport.model_validate_json(record.report_json) if record.report_json else None
    error = ImportErrorOut(code=record.error_code, message=record.error_message or "") if record.error_code else None
    return ImportOut(
        id=record.id,
        kind=record.kind,
        name=record.name or record.source_label,
        source_label=record.source_label,
        status=record.status,
        file_count=record.file_count,
        bytes=record.bytes,
        created_at=iso_z(record.created_at) or "",
        finished_at=iso_z(record.finished_at),
        report=report,
        error=error,
    )


def require_import(session: Session, import_id: str) -> ImportRecord:
    """Return the import or raise `404 import_not_found`."""
    record = repository.get_import(session, import_id)
    if record is None:
        raise ApiError("import_not_found", f"Import '{import_id}' was not found.", 404, {"import_id": import_id})
    return record


def _new_record(
    settings: Settings,
    kind: str,
    label: str,
    name: str | None,
    task: dict[str, Any] | None,
    import_id: str | None = None,
) -> ImportRecord:
    """Create (not yet inserted) a queued record and its folder; `import_id` reuses a reserved id."""
    import_id = import_id or new_id("imp")
    import_dir = settings.imports_dir / import_id
    import_dir.mkdir(parents=True, exist_ok=True)
    return ImportRecord(
        id=import_id,
        kind=kind,
        source_label=label,
        name=name or label,
        status="queued" if task else "ready",
        dir=str(import_dir),
        task_json=json.dumps(task) if task else None,
    )


def upload(
    session: Session,
    settings: Settings,
    files: list[tuple[str | None, BinaryIO]],
    import_id: str | None = None,
    name: str | None = None,
) -> UploadOut:
    """`POST /imports/upload`: store image files, creating the import or appending to an open one.

    Raises:
        ApiError: `404 import_not_found`, `409 import_closed` or `422 no_images_found`.
    """
    if import_id:
        record = require_import(session, import_id)
        if record.kind != "upload" or record.status != "ready":
            raise ApiError("import_closed", "Only a finished upload import can receive more files.", 409)
        created = False
    else:
        record = _new_record(settings, "upload", name or "upload", name, None)
        created = True
    import_dir = Path(record.dir)
    _names, _total, skipped = service.store_files(import_dir, files, only_images=True)
    manifest = service.load_manifest(import_dir)
    if created and not manifest.entries:
        shutil.rmtree(import_dir, ignore_errors=True)
        raise ApiError("no_images_found", "None of the uploaded files is a supported image.", 422, {"skipped": skipped})
    report = service.build_report(import_dir)
    record.file_count, record.bytes, record.report_json = report["files"], report["bytes"], json.dumps(report)
    if created:
        repository.insert_import(session, record)
    else:
        repository.update_counts(session, record.id, report["files"], report["bytes"], json.dumps(report))
    return UploadOut(
        import_id=record.id,
        files_added=len(_names),
        skipped=[SkippedFile(**item) for item in skipped],
    )


def _queue(session: Session, record: ImportRecord) -> ImportAccepted:
    """Insert a queued record and describe it."""
    repository.insert_import(session, record)
    return ImportAccepted(import_id=record.id, status=record.status, kind=record.kind)


def create_folder(session: Session, settings: Settings, request: FolderIn) -> tuple[ImportAccepted, bool]:
    """`POST /imports/folder`.

    Returns:
        `(accepted, queued)`. Reference imports of at most 500 images run at once
        (`queued` is `False`, status 201); everything else is queued (202).

    Raises:
        ApiError: `404 path_not_found`, `403 path_not_allowed` or `422 no_images_found`.
    """
    try:
        root = folder_engine.resolve_folder(request.path, protected=[settings.home])
    except folder_engine.FolderNotFound as error:
        raise ApiError("path_not_found", str(error), 404) from error
    except folder_engine.FolderNotAllowed as error:
        raise ApiError("path_not_allowed", str(error), 403) from error
    extensions = folder_engine.normalize_extensions(request.extensions)
    if not folder_engine.has_images(root, request.recursive, extensions):
        raise ApiError("no_images_found", "The folder has no supported images.", 422)
    task = {
        "type": "folder",
        "path": str(root),
        "recursive": request.recursive,
        "mode": request.mode,
        "extensions": request.extensions,
    }
    record = _new_record(settings, "folder", str(root), request.name or root.name, task)
    small = (
        request.mode == "reference"
        and folder_engine.count_images(root, request.recursive, extensions, SYNC_FOLDER_LIMIT) <= SYNC_FOLDER_LIMIT
    )
    accepted = _queue(session, record)
    if small:
        session.commit()  # the runner reads the row through its own session
        status = runner.run_import(settings, record.id)
        with Session(session.get_bind()) as fresh:
            done = require_import(fresh, record.id)
            return ImportAccepted(import_id=done.id, status=status, kind="folder", files_added=done.file_count), False
    return accepted, True


def create_archive(
    session: Session, settings: Settings, source: Path, uploaded: bool, name: str | None, import_id: str | None = None
) -> ImportAccepted:
    """Queue an archive import after checking its type and safety.

    Raises:
        ApiError: `415 archive_type_unsupported`, `404 path_not_found` or `422 archive_unsafe`.
    """
    if archive_engine.archive_kind(source) is None:
        raise ApiError("archive_type_unsupported", "Use a .zip, .tar, .tar.gz or .tgz archive.", 415)
    if not source.is_file():
        raise ApiError("path_not_found", f"Archive '{source}' was not found.", 404)
    try:
        archive_engine.inspect_archive(source, runner.limits_from(settings))
    except archive_engine.ArchiveUnsafe as error:
        if uploaded:
            source.unlink(missing_ok=True)
        raise ApiError("archive_unsafe", error.detail, 422, {"reason": error.reason}) from error
    task = {"type": "archive", "archive": str(source), "uploaded": uploaded}
    record = _new_record(settings, "archive", source.name, name or source.stem, task, import_id)
    return _queue(session, record)


def create_gdrive(session: Session, settings: Settings, request: GdriveIn) -> ImportAccepted:
    """`POST /imports/gdrive`: classify the link and queue the download.

    Raises:
        ApiError: `400 gdrive_url_invalid`.
    """
    try:
        link = gdrive_engine.classify_url(request.url)
    except gdrive_engine.GdriveInvalidUrl as error:
        raise ApiError("gdrive_url_invalid", str(error), 400) from error
    record = _new_record(
        settings, "gdrive", link.url, request.name or f"drive {link.kind}", {"type": "gdrive", "url": link.url}
    )
    accepted = _queue(session, record)
    accepted.drive_kind = link.kind
    return accepted


def create_video(
    session: Session, settings: Settings, source: Path, uploaded: bool, options: VideoIn, import_id: str | None = None
) -> ImportAccepted:
    """`POST /imports/video`: probe the video and queue frame extraction.

    Raises:
        ApiError: `404 path_not_found` or `415 video_unreadable`.
    """
    if not source.is_file():
        raise ApiError("path_not_found", f"Video '{source}' was not found.", 404)
    try:
        info = video_engine.probe_video(source)
    except video_engine.VideoUnreadable as error:
        if uploaded:
            source.unlink(missing_ok=True)
        raise ApiError("video_unreadable", str(error), 415) from error
    task = {
        "type": "video",
        "video": str(source),
        "uploaded": uploaded,
        "every_n": options.every_n,
        "frames_per_second": options.frames_per_second,
        "max_frames": options.max_frames,
        "dedupe_threshold": options.dedupe_threshold,
    }
    record = _new_record(settings, "video", source.name, options.name or source.stem, task, import_id)
    accepted = _queue(session, record)
    accepted.video = VideoInfoOut(fps=info.fps, frames=info.frames, duration_s=info.duration_s)
    return accepted


def prepare_download_target(settings: Settings, filename: str | None) -> tuple[str, Path]:
    """Reserve an import id and a path under `download/` for an uploaded archive or video.

    Returns:
        `(import_id, path)`; the caller streams the upload into `path` and passes it to
        `create_archive` / `create_video`.
    """
    import_id = new_id("imp")
    folder = settings.imports_dir / import_id / service.DOWNLOAD_DIR
    folder.mkdir(parents=True, exist_ok=True)
    return import_id, folder / service.safe_name(filename)


def list_page(session: Session, page: int, page_size: int) -> Page[ImportOut]:
    """`GET /imports`: newest first."""
    rows, total = repository.list_imports(session, page, page_size)
    return make_page([to_out(row) for row in rows], page, page_size, total)


def get(session: Session, import_id: str) -> ImportOut:
    """`GET /imports/{id}`."""
    return to_out(require_import(session, import_id))


def files_page(session: Session, import_id: str, page: int, page_size: int, q: str | None) -> Page[ImportFileOut]:
    """`GET /imports/{id}/files`: names, sizes, dimensions and thumbnail links."""
    record = require_import(session, import_id)
    import_dir = Path(record.dir)
    entries = service.load_manifest(import_dir).entries
    if q:
        needle = q.lower()
        entries = [entry for entry in entries if needle in entry.name.lower()]
    window = entries[(page - 1) * page_size : page * page_size]
    items: list[ImportFileOut] = []
    for entry in window:
        path = service.entry_path(import_dir, entry)
        width, height = thumbs.image_dimensions(path) if path.is_file() else (None, None)
        items.append(
            ImportFileOut(
                file_id=service.file_id(entry.name),
                name=entry.name,
                width=width,
                height=height,
                bytes=path.stat().st_size if path.is_file() else 0,
                thumb_url=f"/api/v1/imports/{import_id}/files/{service.file_id(entry.name)}/thumb",
                group_id=entry.group_id,
            )
        )
    return make_page(items, page, page_size, len(entries))


def thumbnail_path(session: Session, import_id: str, file_id: str) -> Path:
    """`GET /imports/{id}/files/{file_id}/thumb`: build (or reuse) the WebP thumbnail.

    Raises:
        ApiError: `404 file_not_found` or `404 thumbnail_unavailable`.
    """
    record = require_import(session, import_id)
    import_dir = Path(record.dir)
    for entry in service.load_manifest(import_dir).entries:
        if service.file_id(entry.name) == file_id:
            source = service.entry_path(import_dir, entry)
            if not source.is_file():
                break
            try:
                return thumbs.make_thumbnail(source, import_dir / service.THUMBS_DIR / f"{file_id}.webp")
            except Exception as error:  # unreadable image
                raise ApiError("thumbnail_unavailable", "This image cannot be decoded.", 404) from error
    raise ApiError("file_not_found", f"File '{file_id}' was not found in this import.", 404)


def delete(session: Session, import_id: str) -> None:
    """`DELETE /imports/{id}`: remove the row and the files.

    Raises:
        ApiError: `404 import_not_found` or `409 import_in_use`.
    """
    record = require_import(session, import_id)
    if record.status in ("queued", "running") or repository.active_jobs_using(session, import_id):
        raise ApiError("import_in_use", "A running import or job still uses these files.", 409)
    repository.delete_import(session, import_id)
    shutil.rmtree(record.dir, ignore_errors=True)


def event_terminal(engine: Engine, import_id: str) -> bool:
    """Whether the import finished (used by the SSE stream)."""
    return repository.is_terminal(engine, import_id)


class ImportsAdapter:
    """`ImportsPort` backed by the `imports` table and the import folders."""

    def get(self, settings: Settings, import_id: str) -> ImportInfo | None:
        """Return the import or `None`."""
        with session_scope(get_engine(settings)) as session:
            record = repository.get_import(session, import_id)
            if record is None:
                return None
            return ImportInfo(id=record.id, file_count=record.file_count, dir=Path(record.dir), status=record.status)

    def list_files(self, settings: Settings, import_id: str) -> list[Path]:
        """Return the import's files in upload order."""
        info = self.get(settings, import_id)
        return service.list_import_files(info.dir) if info else []

    def file_groups(self, settings: Settings, import_id: str) -> dict[str, str]:
        """Return `{file path: group_id}` for video frames."""
        info = self.get(settings, import_id)
        return service.file_groups(info.dir) if info else {}

    def resolve_file(self, settings: Settings, import_id: str, file_id: str) -> Path | None:
        """Return the path of the file with `file_id`, used by the pre-processing previews."""
        info = self.get(settings, import_id)
        if info is None:
            return None
        for entry in service.load_manifest(info.dir).entries:
            if service.file_id(entry.name) == file_id:
                path = service.entry_path(info.dir, entry)
                return path if path.is_file() else None
        return None
