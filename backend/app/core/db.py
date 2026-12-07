"""SQLite engine, sessions and Alembic migrations.

The database lives in `<home>/annotationflow.db` and runs in WAL mode with a
busy timeout so the API can read while workers write (see docs:
01-system-design/03-job-runner). Migrations are applied lazily the first time an
engine is created for a file, in every process (API and worker).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from fastapi import Depends
from sqlalchemy import Engine, event
from sqlalchemy.exc import OperationalError
from sqlmodel import Session, create_engine

from app.core.config import Settings, get_settings

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"
BUSY_TIMEOUT_MS = 5000

_engines: dict[str, Engine] = {}
_lock = threading.Lock()


def sqlite_url(db_path: Path) -> str:
    """Return the SQLAlchemy URL for a SQLite file."""
    return f"sqlite:///{db_path}"


def _apply_pragmas(dbapi_connection: Any, _record: Any) -> None:
    """Set WAL mode, busy timeout and foreign keys on every new connection."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def make_engine(db_path: Path) -> Engine:
    """Create an engine for `db_path` with the WAL pragmas installed (no migration)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        sqlite_url(db_path),
        connect_args={"check_same_thread": False, "timeout": BUSY_TIMEOUT_MS / 1000},
    )
    event.listen(engine, "connect", _apply_pragmas)
    return engine


def alembic_config(db_path: Path) -> Config:
    """Build a programmatic Alembic config bound to one database file."""
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    config.set_main_option("sqlalchemy.url", sqlite_url(db_path).replace("%", "%%"))
    return config


def run_migrations(db_path: Path, revision: str = "head") -> None:
    """Upgrade the database to `revision`.

    Two processes may start at the same time; the loser of the race sees
    "already exists" errors, so the upgrade is retried a few times.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        try:
            command.upgrade(alembic_config(db_path), revision)
            return
        except OperationalError:
            if attempt == 4:
                raise
            time.sleep(0.2 * (attempt + 1))


def downgrade(db_path: Path, revision: str = "base") -> None:
    """Downgrade the database to `revision` (used by tests and recovery)."""
    command.downgrade(alembic_config(db_path), revision)


def get_engine(settings: Settings | None = None) -> Engine:
    """Return the cached engine for the configured database, migrating it on first use."""
    settings = settings or get_settings()
    key = str(settings.db_path)
    with _lock:
        engine = _engines.get(key)
        if engine is None:
            run_migrations(settings.db_path)
            engine = make_engine(settings.db_path)
            _engines[key] = engine
        return engine


def dispose_engines() -> None:
    """Dispose and forget every cached engine (tests, shutdown)."""
    with _lock:
        for engine in _engines.values():
            engine.dispose()
        _engines.clear()


@contextmanager
def session_scope(engine: Engine) -> Iterator[Session]:
    """Open a session, commit on success and roll back on error."""
    session = Session(engine, expire_on_commit=False)
    try:
        yield session
        session.commit()
    except BaseException:
        session.rollback()
        raise
    finally:
        session.close()


def get_engine_dependency(settings: Settings = Depends(get_settings)) -> Engine:
    """FastAPI dependency returning the engine for the (possibly overridden) settings."""
    return get_engine(settings)


def get_session(engine: Engine = Depends(get_engine_dependency)) -> Iterator[Session]:
    """FastAPI dependency that yields a session; commits on success, rolls back on error."""
    with session_scope(engine) as session:
        yield session
