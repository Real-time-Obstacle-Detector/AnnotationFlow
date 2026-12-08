"""Where downloaded catalog models live and their rows in `models` / `model_files` (D16, D17).

Layout: `<models>/catalog/<id>/<revision>/<file>` for finished files and
`<models>/.partial/<id>/<revision>/<file>.part` while downloading.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from sqlalchemy import delete
from sqlmodel import Session, col, select

from app import __version__
from app.core.config import Settings
from app.core.timeutil import iso_z, utcnow
from app.services.models.catalog.models import ModelFile, ModelRecord
from app.services.models.catalog.schema import CatalogEntry


def model_dir(settings: Settings, entry: CatalogEntry) -> Path:
    """Folder of the finished files of one pinned version."""
    return settings.effective_models_dir / "catalog" / entry.id / entry.revision


def partial_root(settings: Settings) -> Path:
    """Folder of unfinished downloads."""
    return settings.effective_models_dir / ".partial"


def partial_dir(settings: Settings, entry: CatalogEntry) -> Path:
    """Folder of the unfinished files of one pinned version."""
    return partial_root(settings) / entry.id / entry.revision


def folder_size(folder: Path) -> int:
    """Bytes of the files below a folder (0 when it does not exist)."""
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) if folder.is_dir() else 0


def row_for(session: Session, catalog_id: str) -> ModelRecord | None:
    """The model row of a catalog entry, if it was ever downloaded."""
    return session.exec(
        select(ModelRecord).where(ModelRecord.origin == "catalog", ModelRecord.catalog_id == catalog_id)
    ).first()


def catalog_rows(session: Session) -> list[ModelRecord]:
    """Every catalog model row, newest first."""
    statement = select(ModelRecord).where(ModelRecord.origin == "catalog").order_by(col(ModelRecord.added_at).desc())
    return list(session.exec(statement))


def mark_ready(session: Session, settings: Settings, entry: CatalogEntry, record: ModelRecord) -> None:
    """Record the verified files, write `manifest.json` and set the model `ready`."""
    folder = model_dir(settings, entry)
    session.connection().execute(delete(ModelFile).where(col(ModelFile.model_id) == record.id))
    session.add_all(
        ModelFile(model_id=record.id, rel_path=f.path, sha256=f.sha256, size_bytes=f.size, verified_at=utcnow())
        for f in entry.files
    )
    record.state = "ready"
    record.path = str(folder)
    record.revision = entry.revision
    record.size_bytes = entry.size_bytes
    session.add(record)
    manifest = {
        "schema": 1,
        "catalog_id": entry.id,
        "revision": entry.revision,
        "provider": entry.source.provider,
        "source": entry.source.model_dump(exclude_none=True),
        "license": entry.license.spdx,
        "license_accepted_at": iso_z(record.license_accepted_at),
        "files": [f.model_dump(exclude={"remote"}) for f in entry.files],
        "downloaded_at": iso_z(utcnow()),
        "app_version": __version__,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def delete_model(session: Session, settings: Settings, record: ModelRecord) -> None:
    """Forget a catalog model and delete its files and partial files."""
    session.connection().execute(delete(ModelFile).where(col(ModelFile.model_id) == record.id))
    session.connection().execute(delete(ModelRecord).where(col(ModelRecord.id) == record.id))
    shutil.rmtree(settings.effective_models_dir / "catalog" / str(record.catalog_id), ignore_errors=True)
    shutil.rmtree(partial_root(settings) / str(record.catalog_id), ignore_errors=True)
