"""The import worker claims queued imports and recovers ones a crashed worker left running."""

from __future__ import annotations

import json
from pathlib import Path

from app.core.config import Settings
from app.core.db import get_engine, session_scope
from app.services.imports import repository
from app.services.imports.models import ImportRecord
from app.worker.import_worker import ImportWorker
from tests.support import make_images


def queue_folder(settings: Settings, import_id: str, root: Path) -> None:
    """Insert a queued folder import."""
    import_dir = settings.imports_dir / import_id
    import_dir.mkdir(parents=True)
    task = {"type": "folder", "path": str(root), "recursive": True, "mode": "copy", "extensions": None}
    record = ImportRecord(
        id=import_id,
        kind="folder",
        status="queued",
        dir=str(import_dir),
        task_json=json.dumps(task),
        source_label=str(root),
    )
    with session_scope(get_engine(settings)) as session:
        repository.insert_import(session, record)


def test_worker_runs_queued_imports_in_order(tmp_path: Path, settings: Settings) -> None:
    """`run_once` claims the oldest queued import, runs it and reports an empty queue afterwards."""
    root = tmp_path / "photos"
    make_images(root, ["a.png", "b.png"])
    queue_folder(settings, "imp_one", root)
    worker = ImportWorker(settings)
    assert worker.run_once() is True
    assert worker.run_once() is False
    with session_scope(get_engine(settings)) as session:
        record = repository.get_import(session, "imp_one")
        assert record is not None and (record.status, record.file_count) == ("ready", 2)
    log = (settings.imports_dir / "imp_one" / "logs" / "import.txt").read_text()
    assert "#import" in log and "a.png" in log


def test_running_imports_are_requeued_after_a_crash(tmp_path: Path, settings: Settings) -> None:
    """Imports stuck in `running` go back to `queued` when the supervisor starts."""
    queue_folder(settings, "imp_stuck", tmp_path)
    engine = get_engine(settings)
    assert repository.claim_next(engine) == "imp_stuck"
    assert repository.requeue_running(engine) == ["imp_stuck"]
    assert repository.claim_next(engine) == "imp_stuck"


def test_failed_task_is_recorded(tmp_path: Path, settings: Settings) -> None:
    """A folder that vanished fails the import with a code instead of crashing the worker."""
    queue_folder(settings, "imp_gone", tmp_path / "missing")
    assert ImportWorker(settings).run_once() is True
    with session_scope(get_engine(settings)) as session:
        record = repository.get_import(session, "imp_gone")
        assert record is not None and (record.status, record.error_code) == ("failed", "path_not_allowed")
