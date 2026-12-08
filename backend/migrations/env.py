"""Alembic environment: uses the SQLModel metadata and the app database unless a URL is given."""

from __future__ import annotations

from alembic import context
from sqlalchemy import create_engine
from sqlmodel import SQLModel

from app.bootstrap import load_models
from app.core.config import get_settings
from app.core.db import sqlite_url

load_models()
target_metadata = SQLModel.metadata
config = context.config


def _url() -> str:
    """Return the configured URL or the default app database URL."""
    return config.get_main_option("sqlalchemy.url") or sqlite_url(get_settings().db_path)


def run_migrations_offline() -> None:
    """Emit SQL without a live connection."""
    context.configure(url=_url(), target_metadata=target_metadata, literal_binds=True, render_as_batch=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations against a live connection."""
    engine = create_engine(_url())
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata, render_as_batch=True)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
