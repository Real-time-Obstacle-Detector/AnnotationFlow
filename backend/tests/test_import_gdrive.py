"""Google Drive links: classification and the mocked download task (IM-04). No network is used."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.db import get_engine, session_scope
from app.services.imports import repository, runner
from app.services.imports.engine import gdrive
from app.services.imports.models import ImportRecord
from tests.support import make_images


@pytest.mark.parametrize(
    "url,kind",
    [
        ("https://drive.google.com/file/d/1AbCdEfGhIjKlMn/view?usp=sharing", "file"),
        ("https://drive.google.com/open?id=1AbCdEfGhIjKlMn", "file"),
        ("https://drive.google.com/uc?export=download&id=1AbCdEfGhIjKlMn", "file"),
        ("https://drive.google.com/drive/folders/1AbCdEfGhIjKlMn?usp=sharing", "folder"),
        ("https://drive.google.com/drive/u/1/folders/1AbCdEfGhIjKlMn", "folder"),
    ],
)
def test_classify_url(url: str, kind: str) -> None:
    """File and folder share links are recognised and normalised."""
    link = gdrive.classify_url(url)
    assert link.kind == kind and link.drive_id == "1AbCdEfGhIjKlMn"


@pytest.mark.parametrize(
    "url", ["https://example.com/file/d/1AbCdEfGhIjKlMn/view", "not a url", "https://drive.google.com/"]
)
def test_invalid_urls(url: str) -> None:
    """Other hosts and links without an id are rejected."""
    with pytest.raises(gdrive.GdriveInvalidUrl):
        gdrive.classify_url(url)


class FakeDrive:
    """A downloader that copies local fixtures instead of calling Google."""

    def __init__(self, source: Path | None = None, error: Exception | None = None, listed: int = 3) -> None:
        self.source, self.error, self.listed = source, error, listed
        self.calls: list[str] = []

    def list_folder(self, url: str) -> list[str]:
        self.calls.append("list")
        if self.error:
            raise self.error
        return [f"f{i}.png" for i in range(self.listed)]

    def download_folder(self, url: str, output: Path) -> list[Path]:
        self.calls.append("folder")
        assert self.source is not None
        out = []
        for path in sorted(self.source.glob("*")):
            target = output / path.name
            target.write_bytes(path.read_bytes())
            out.append(target)
        return out

    def download_file(self, url: str, output: Path) -> Path | None:
        self.calls.append("file")
        if self.error:
            raise self.error
        assert self.source is not None
        target = output / "pic.png"
        target.write_bytes(next(iter(sorted(self.source.glob("*")))).read_bytes())
        return target


@pytest.fixture
def drive_settings(tmp_path: Path) -> Iterator[Settings]:
    """Settings on a temp home; the downloader is restored afterwards."""
    previous = gdrive.get_downloader()
    yield Settings(_env_file=None, annotationflow_home=tmp_path / "home")  # type: ignore[call-arg]
    gdrive.set_downloader(previous)


def queue(settings: Settings, url: str) -> str:
    """Insert a queued Drive import and return its id."""
    import_dir = settings.imports_dir / "imp_drive"
    import_dir.mkdir(parents=True)
    record = ImportRecord(
        id="imp_drive",
        kind="gdrive",
        source_label=url,
        status="queued",
        dir=str(import_dir),
        task_json=json.dumps({"type": "gdrive", "url": url}),
    )
    with session_scope(get_engine(settings)) as session:
        repository.insert_import(session, record)
    return record.id


def test_folder_download_is_ingested(tmp_path: Path, drive_settings: Settings) -> None:
    """A mocked public folder becomes a ready import with its images."""
    make_images(tmp_path / "remote", ["a.png", "b.png", "c.png"])
    gdrive.set_downloader(FakeDrive(tmp_path / "remote"))
    import_id = queue(drive_settings, "https://drive.google.com/drive/folders/1AbCdEfGhIjKlMn")
    assert runner.run_import(drive_settings, import_id) == "ready"
    with session_scope(get_engine(drive_settings)) as session:
        record = repository.get_import(session, import_id)
        assert record is not None and (record.status, record.file_count) == ("ready", 3)


def test_not_public_is_reported_on_the_import(tmp_path: Path, drive_settings: Settings) -> None:
    """A private link ends in `failed` with `gdrive_not_public`."""
    error = gdrive.GdriveError("gdrive_not_public", gdrive.NOT_PUBLIC_MESSAGE)
    gdrive.set_downloader(FakeDrive(error=error))
    import_id = queue(drive_settings, "https://drive.google.com/file/d/1AbCdEfGhIjKlMn/view")
    assert runner.run_import(drive_settings, import_id) == "failed"
    with session_scope(get_engine(drive_settings)) as session:
        record = repository.get_import(session, import_id)
        assert record is not None and record.error_code == "gdrive_not_public"


def test_big_folder_is_refused(tmp_path: Path, drive_settings: Settings) -> None:
    """A folder listing above the configured limit fails with `gdrive_folder_too_large`."""
    drive_settings.gdrive_max_files = 2
    gdrive.set_downloader(FakeDrive(tmp_path, listed=5))
    import_id = queue(drive_settings, "https://drive.google.com/drive/folders/1AbCdEfGhIjKlMn")
    assert runner.run_import(drive_settings, import_id) == "failed"
    with session_scope(get_engine(drive_settings)) as session:
        record = repository.get_import(session, import_id)
        assert record is not None and record.error_code == "gdrive_folder_too_large"


def testtranslate_error_maps_gdown_errors() -> None:
    """gdown and network exceptions map to the three documented codes."""
    from gdown.exceptions import FileURLRetrievalError

    assert gdrive.translate_error(FileURLRetrievalError("Cannot retrieve the public link")).code == "gdrive_not_public"
    assert gdrive.translate_error(RuntimeError("Maximum number of files exceeded")).code == "gdrive_folder_too_large"
    assert gdrive.translate_error(ConnectionError("down")).code == "gdrive_unreachable"
