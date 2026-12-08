"""API contract of the imports service (see docs: 11-image-importing/API)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SkippedFile(BaseModel):
    """A file that was not imported and why (`unsupported_type`, `hidden`, `symlink`, `near_duplicate`)."""

    name: str
    reason: str


class ImportReport(BaseModel):
    """Counts shown in the import report."""

    files: int = 0
    bytes: int = 0
    skipped: dict[str, int] = Field(default_factory=dict)
    skipped_samples: list[SkippedFile] = Field(default_factory=list)
    duplicates_in_import: int = 0
    sources: dict[str, int] = Field(default_factory=dict)
    groups: int = 0


class ImportErrorOut(BaseModel):
    """Why a background import failed."""

    code: str
    message: str


class ImportOut(BaseModel):
    """Response of `GET /imports/{id}` and list items."""

    id: str
    kind: str
    name: str
    source_label: str
    status: Literal["queued", "running", "ready", "failed"]
    file_count: int
    bytes: int
    created_at: str
    finished_at: str | None = None
    report: ImportReport | None = None
    error: ImportErrorOut | None = None


class UploadOut(BaseModel):
    """Response of `POST /imports/upload`."""

    import_id: str
    files_added: int
    skipped: list[SkippedFile] = Field(default_factory=list)


class VideoInfoOut(BaseModel):
    """Video facts returned when a video import is accepted."""

    fps: float
    frames: int
    duration_s: float


class ImportAccepted(BaseModel):
    """Response of the background import routes: follow `GET /imports/{id}/events`."""

    import_id: str
    status: str
    kind: str
    files_added: int | None = None
    video: VideoInfoOut | None = None
    drive_kind: Literal["file", "folder"] | None = None


class FolderIn(BaseModel):
    """Body of `POST /imports/folder`."""

    path: str = Field(min_length=1)
    recursive: bool = True
    mode: Literal["copy", "reference"] = "copy"
    extensions: list[str] | None = None
    name: str | None = None


class ArchiveIn(BaseModel):
    """Fields of `POST /imports/archive`: a local `path`, or a multipart `file` instead."""

    path: str | None = None
    name: str | None = None


class GdriveIn(BaseModel):
    """Body of `POST /imports/gdrive`."""

    url: str = Field(min_length=1)
    name: str | None = None


class VideoIn(BaseModel):
    """Options of `POST /imports/video`; the video is a multipart `file` or a local `path`."""

    path: str | None = None
    every_n: int | None = Field(default=None, ge=1)
    frames_per_second: float | None = Field(default=None, gt=0)
    max_frames: int | None = Field(default=None, ge=1)
    dedupe_threshold: float = Field(default=3.0, ge=0, le=255)
    name: str | None = None


class ImportFileOut(BaseModel):
    """One file of an import with its thumbnail address."""

    file_id: str
    name: str
    width: int | None = None
    height: int | None = None
    bytes: int
    thumb_url: str
    group_id: str | None = None
