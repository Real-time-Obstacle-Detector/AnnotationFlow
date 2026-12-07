"""Use cases of the imports service and its `ImportsPort` implementation.

Phase 0 only registers multipart uploads (the v0.1 behaviour). The other sources
(folder, archive, Google Drive, video) arrive in Phase 1 behind the same table.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import BinaryIO

from sqlmodel import Session

from app.core.config import Settings
from app.core.db import get_engine, session_scope
from app.core.ids import new_id
from app.core.ports import ImportInfo
from app.services.imports import repository, service
from app.services.imports.models import ImportRecord


def register_upload(
    session: Session,
    settings: Settings,
    files: Iterable[tuple[str | None, BinaryIO]],
    label: str = "upload",
) -> ImportRecord:
    """Store uploaded files and create an `upload` import row."""
    import_id = new_id("imp")
    import_dir = settings.imports_dir / import_id
    names, total = service.store_files(import_dir, files)
    record = ImportRecord(
        id=import_id,
        kind="upload",
        source_label=label,
        status="ready",
        file_count=len(names),
        bytes=total,
        dir=str(import_dir),
    )
    return repository.insert_import(session, record)


class ImportsAdapter:
    """`ImportsPort` backed by the `imports` table and the import folders."""

    def get(self, settings: Settings, import_id: str) -> ImportInfo | None:
        """Return the import or `None`."""
        with session_scope(get_engine(settings)) as session:
            record = repository.get_import(session, import_id)
            if record is None:
                return None
            return ImportInfo(id=record.id, file_count=record.file_count, dir=Path(record.dir))

    def list_files(self, settings: Settings, import_id: str) -> list[Path]:
        """Return the import's files in upload order."""
        info = self.get(settings, import_id)
        return service.list_import_files(info.dir) if info else []
