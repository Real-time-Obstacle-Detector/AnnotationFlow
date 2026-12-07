"""Executes one queued import task (folder, archive, Google Drive or video).

The worker process claims a queued `imports` row and calls `run_import`. The task
logs every file with the `#import` tag to `imports/<id>/logs/`, publishes
`progress`, `log` and `import_status` events (read through `GET /imports/{id}/events`)
and ends in `ready` with a report, or `failed` with an error code.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from sqlalchemy import Engine
from sqlmodel import Session

from app.core.config import Settings
from app.core.db import get_engine
from app.core.events import EventEmitter
from app.core.ids import new_id
from app.core.logging import JobLogger, StageLogger
from app.services.imports import repository, service
from app.services.imports.engine import archive as archive_engine
from app.services.imports.engine import folder as folder_engine
from app.services.imports.engine import gdrive as gdrive_engine
from app.services.imports.engine import video as video_engine
from app.services.imports.service import DOWNLOAD_DIR, Manifest
from app.shared.imageio import is_archive, is_supported_image


class ImportFailure(Exception):
    """A task cannot continue; `code` is stored on the import and shown in the UI."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def limits_from(settings: Settings) -> archive_engine.ArchiveLimits:
    """Return the archive limits configured in settings."""
    return archive_engine.ArchiveLimits(
        max_files=settings.import_max_files, max_bytes=settings.import_max_bytes, max_ratio=settings.import_max_ratio
    )


class TaskContext:
    """Logger, emitter and bookkeeping shared by the task implementations."""

    def __init__(self, settings: Settings, import_dir: Path, log: StageLogger, emitter: EventEmitter) -> None:
        self.settings = settings
        self.import_dir = import_dir
        self.log = log
        self.emitter = emitter
        self.manifest = Manifest()

    def file_added(self, path: Path, size: int, verb: str = "imported") -> None:
        """Log one imported image."""
        self.log.info(
            f"{verb} {path.name} ({size / 1024:.0f} KB)",
            image=path.name,
            data={"event": "file_imported", "bytes": size},
        )

    def progress(self, done: int, total: int, bytes_done: int | None = None, bytes_total: int | None = None) -> None:
        """Publish progress; bytes are included for downloads."""
        if bytes_done is None:
            self.emitter.progress("import", done, total)
        else:
            self.emitter.emit(
                "progress",
                {"stage": "import", "done": done, "total": total, "bytes_done": bytes_done, "bytes_total": bytes_total},
            )


def _reset(import_dir: Path) -> None:
    """Forget the output of an earlier attempt (the `download/` folder stays so Drive can resume)."""
    for name in ("files", "thumbs", "extract"):
        shutil.rmtree(import_dir / name, ignore_errors=True)
    (import_dir / service.MANIFEST).unlink(missing_ok=True)


def _ingest_archive(ctx: TaskContext, archive: Path, source: str) -> None:
    """Extract an archive safely and move its images into the import."""
    extract_dir = ctx.import_dir / "extract"
    try:
        result = archive_engine.extract_archive(
            archive,
            extract_dir,
            limits_from(ctx.settings),
            on_member=lambda done, total: ctx.progress(done, total),
        )
    except archive_engine.ArchiveUnsafe as error:
        shutil.rmtree(extract_dir, ignore_errors=True)
        ctx.log.error(
            f"rejected {archive.name}: {error.detail}",
            image=archive.name,
            data={"event": "archive_unsafe", "reason": error.reason},
        )
        raise ImportFailure("archive_unsafe", f"{error.detail} (reason: {error.reason})") from error
    for name, reason in result.skipped:
        ctx.manifest.add_skipped(name, reason)
    folder_engine.ingest(
        ctx.import_dir,
        ctx.manifest,
        [(path, None) for _name, path in result.files],
        mode="move",
        source=source,
        on_file=ctx.file_added,
    )
    shutil.rmtree(extract_dir, ignore_errors=True)
    skipped = len(result.skipped)
    ctx.log.info(
        f"extracted {len(result.files)} images from {archive.name}, skipped {skipped} other files",
        image=archive.name,
        data={"event": "archive_extracted", "images": len(result.files), "skipped": skipped},
    )


def _run_folder(ctx: TaskContext, task: dict[str, Any]) -> None:
    """Import a local folder by copying or referencing its images."""
    try:
        root = folder_engine.resolve_folder(task["path"], protected=[ctx.settings.home])
    except (folder_engine.FolderNotAllowed, folder_engine.FolderNotFound) as error:
        raise ImportFailure("path_not_allowed", str(error)) from error
    extensions = folder_engine.normalize_extensions(task.get("extensions"))
    found = list(folder_engine.walk_folder(root, bool(task.get("recursive", True)), extensions))
    total = sum(1 for _path, reason in found if reason is None)
    ctx.log.info(f"found {total} images in {root}", data={"event": "folder_scanned", "images": total})
    done = 0

    def on_file(path: Path, size: int) -> None:
        nonlocal done
        done += 1
        ctx.file_added(path, size, "referenced" if task.get("mode") == "reference" else "copied")
        ctx.progress(done, total)

    folder_engine.ingest(ctx.import_dir, ctx.manifest, found, str(task.get("mode", "copy")), "folder", on_file=on_file)
    if not ctx.manifest.entries:
        raise ImportFailure("no_images_found", "The folder has no supported images.")


def _run_archive(ctx: TaskContext, task: dict[str, Any]) -> None:
    """Import images from an uploaded or local ZIP/TAR archive."""
    archive = Path(task["archive"])
    if not archive.is_file():
        raise ImportFailure("path_not_found", f"Archive '{archive}' was not found.")
    _ingest_archive(ctx, archive, f"archive:{archive.name}")
    if task.get("uploaded"):
        archive.unlink(missing_ok=True)


def _run_gdrive(ctx: TaskContext, task: dict[str, Any]) -> None:
    """Download a public Drive file or folder with gdown, then ingest what arrived."""
    link = gdrive_engine.classify_url(str(task["url"]))
    downloader = gdrive_engine.get_downloader()
    target = ctx.import_dir / DOWNLOAD_DIR / "drive"
    target.mkdir(parents=True, exist_ok=True)

    def report(files_done: int, bytes_done: int) -> None:
        ctx.progress(files_done, total_files, bytes_done)

    total_files = 1
    try:
        if link.kind == "folder":
            names = downloader.list_folder(link.url)
            total_files = len(names)
            if total_files > ctx.settings.gdrive_max_files:
                raise gdrive_engine.GdriveError(
                    "gdrive_folder_too_large",
                    f"The folder has {total_files} files (limit {ctx.settings.gdrive_max_files}). "
                    "Share a ZIP file instead.",
                )
            ctx.log.info(
                f"drive folder lists {total_files} files", data={"event": "drive_listed", "files": total_files}
            )
            with gdrive_engine.ProgressWatcher(target, report):
                downloader.download_folder(link.url, target)
        else:
            ctx.log.info("downloading drive file", data={"event": "drive_file"})
            with gdrive_engine.ProgressWatcher(target, report):
                if downloader.download_file(link.url, target) is None:
                    raise gdrive_engine.GdriveError("gdrive_not_public", gdrive_engine.NOT_PUBLIC_MESSAGE)
    except gdrive_engine.GdriveError as error:
        ctx.log.error(error.message, data={"event": "drive_failed", "code": error.code})
        raise ImportFailure(error.code, error.message) from error
    ctx.log.info("download finished", data={"event": "drive_downloaded"})

    candidates: list[tuple[Path, str | None]] = []
    for path in sorted(item for item in target.rglob("*") if item.is_file()):
        if is_archive(path.name):
            _ingest_archive(ctx, path, f"gdrive:{path.name}")
        elif is_supported_image(path.name):
            candidates.append((path, None))
        else:
            candidates.append((path, "unsupported_type"))
    folder_engine.ingest(ctx.import_dir, ctx.manifest, candidates, mode="move", source="gdrive", on_file=ctx.file_added)
    if not ctx.manifest.entries:
        raise ImportFailure("no_images_found", "The Drive link contained no supported images.")


def _run_video(ctx: TaskContext, task: dict[str, Any]) -> None:
    """Extract frames of a video into the import; all frames share one group id."""
    video = Path(task["video"])
    if not video.is_file():
        raise ImportFailure("path_not_found", f"Video '{video}' was not found.")
    try:
        info = video_engine.probe_video(video)
    except video_engine.VideoUnreadable as error:
        raise ImportFailure("video_unreadable", str(error)) from error
    ctx.log.info(
        f"video {video.name}: {info.frames} frames at {info.fps:g} fps, {info.duration_s:g} s",
        image=video.name,
        data={"event": "video_probed", "frames": info.frames, "fps": info.fps},
    )
    frames_dir = ctx.import_dir / DOWNLOAD_DIR / "frames" / video.stem
    shutil.rmtree(frames_dir, ignore_errors=True)
    try:
        result = video_engine.extract_frames(
            video,
            frames_dir,
            every_n=task.get("every_n"),
            frames_per_second=task.get("frames_per_second"),
            max_frames=task.get("max_frames"),
            dedupe_threshold=float(task.get("dedupe_threshold", 3.0)),
            on_frame=lambda _path, index: ctx.progress(min(index + 1, info.frames), info.frames),
            on_dropped=lambda index: ctx.log.info(
                f"dropped frame {index}, almost identical to the previous one",
                image=video.name,
                data={"event": "frame_dropped", "frame": index},
            ),
        )
    except video_engine.VideoUnreadable as error:
        raise ImportFailure("video_unreadable", str(error)) from error
    folder_engine.ingest(
        ctx.import_dir,
        ctx.manifest,
        [(path, None) for path in result.saved],
        mode="move",
        source=f"video:{video.name}",
        group_id=new_id("grp"),
        on_file=lambda path, size: ctx.file_added(path, size, "saved frame"),
    )
    if result.dropped_similar:
        ctx.manifest.skipped["near_duplicate"] += result.dropped_similar
    shutil.rmtree(frames_dir, ignore_errors=True)
    if not ctx.manifest.entries:
        raise ImportFailure("no_images_found", "No frames could be read from the video.")
    ctx.log.info(
        f"saved {len(result.saved)} frames, dropped {result.dropped_similar} near-identical frames",
        image=video.name,
        data={"event": "video_done", "saved": len(result.saved), "dropped": result.dropped_similar},
    )
    if task.get("uploaded"):
        video.unlink(missing_ok=True)


_TASKS = {"folder": _run_folder, "archive": _run_archive, "gdrive": _run_gdrive, "video": _run_video}


def run_import(settings: Settings, import_id: str, engine: Engine | None = None) -> str:
    """Run the queued task of an import to a terminal state and return it (`ready` or `failed`).

    The row must be `queued` or `running` and carry `task_json`. Failures never
    raise: they are recorded on the row, logged and published as events.
    """
    engine = engine or get_engine(settings)
    with Session(engine) as session:
        record = repository.get_import(session, import_id)
        if record is None or not record.task_json:
            return "failed"
        task: dict[str, Any] = json.loads(record.task_json)
        import_dir = Path(record.dir)

    emitter = EventEmitter(engine, import_id)
    logger = JobLogger(import_id, import_dir / "logs", sink=emitter)
    ctx = TaskContext(settings, import_dir, logger.bind("import"), emitter)
    status, code, message = "ready", None, None
    try:
        emitter.emit("import_status", {"status": "running"})
        _reset(import_dir)
        ctx.log.info(f"import started ({task['type']})", data={"event": "import_started", "type": task["type"]})
        _TASKS[task["type"]](ctx, task)
    except ImportFailure as error:
        status, code, message = "failed", error.code, error.message
        ctx.log.error(f"import failed: {error.message}", data={"event": "import_failed", "code": error.code})
    except Exception as error:  # a task bug must not kill the worker
        status, code, message = "failed", "internal_error", f"{type(error).__name__}: {error}"
        ctx.log.error(f"import failed: {message}", data={"event": "import_failed", "code": code})
    report: dict[str, Any] | None = None
    try:
        service.save_manifest(import_dir, ctx.manifest)
        report = service.build_report(import_dir)
        if status == "ready":
            ctx.log.info(
                f"import ready: {report['files']} images, {report['bytes']} bytes",
                data={"event": "import_ready", "files": report["files"]},
            )
    finally:
        emitter.flush()
        files = int(report["files"]) if report else 0
        size = int(report["bytes"]) if report else 0
        repository.finish(engine, import_id, status, files, size, json.dumps(report) if report else None, code, message)
        emitter.emit("import_status", {"status": status, "error_code": code})
        logger.close()
    return status
