"""Tests for the SQLite engine, WAL pragmas and the Alembic migrations."""

from pathlib import Path

from sqlalchemy import inspect, text

from app.core.db import downgrade, make_engine, run_migrations

EXPECTED_TABLES = {
    "jobs",
    "job_events",
    "job_items",
    "presets",
    "imports",
    "models",
    "model_files",
    "downloads",
    "runtimes",
    "settings",
}


def test_migration_up_creates_all_tables(tmp_path: Path) -> None:
    """The initial migration creates every table of the data model."""
    db_path = tmp_path / "db" / "af.db"
    run_migrations(db_path)
    tables = set(inspect(make_engine(db_path)).get_table_names())
    assert tables >= EXPECTED_TABLES
    assert "alembic_version" in tables


def test_migration_down_removes_tables_and_up_is_repeatable(tmp_path: Path) -> None:
    """Downgrading to base drops the schema and upgrading again restores it."""
    db_path = tmp_path / "af.db"
    run_migrations(db_path)
    downgrade(db_path, "base")
    assert not (EXPECTED_TABLES & set(inspect(make_engine(db_path)).get_table_names()))
    run_migrations(db_path)
    run_migrations(db_path)  # idempotent at head
    assert set(inspect(make_engine(db_path)).get_table_names()) >= EXPECTED_TABLES


def test_engine_uses_wal_and_busy_timeout(tmp_path: Path) -> None:
    """Every connection runs in WAL mode with a busy timeout (job-runner doc section 1)."""
    engine = make_engine(tmp_path / "af.db")
    with engine.connect() as connection:
        assert connection.execute(text("PRAGMA journal_mode")).scalar() == "wal"
        assert connection.execute(text("PRAGMA busy_timeout")).scalar() == 5000
        assert connection.execute(text("PRAGMA foreign_keys")).scalar() == 1


def test_job_indexes_exist(tmp_path: Path) -> None:
    """The queue index of the data model is created."""
    db_path = tmp_path / "af.db"
    run_migrations(db_path)
    index_names = {index["name"] for index in inspect(make_engine(db_path)).get_indexes("jobs")}
    assert "ix_jobs_queue" in index_names
