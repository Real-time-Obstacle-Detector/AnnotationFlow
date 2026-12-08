"""Queries of the runtimes service: the `runtimes` table (install state of each env)."""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import Engine
from sqlmodel import Session, select

from app.core.timeutil import utcnow
from app.services.models.runtimes.models import RuntimeRecord


def get(engine: Engine, name: str) -> RuntimeRecord | None:
    """Return the stored record of a runtime, or `None`."""
    with Session(engine) as session:
        return session.get(RuntimeRecord, name)


def save(engine: Engine, name: str, **fields: Any) -> RuntimeRecord:
    """Create or update the record of a runtime."""
    with Session(engine, expire_on_commit=False) as session:
        record = session.get(RuntimeRecord, name) or RuntimeRecord(name=name)
        for key, value in fields.items():
            setattr(record, key, value)
        session.add(record)
        session.commit()
        return record


def start_install(engine: Engine, name: str, install_id: str, accelerator: str) -> None:
    """Mark a runtime as installing under a new install id."""
    save(engine, name, status="installing", install_id=install_id, accelerator=accelerator, error_message=None)


def finish_install(
    engine: Engine, name: str, packages: dict[str, str], python: str, env_path: str, size_bytes: int
) -> None:
    """Mark an install as ready."""
    save(
        engine,
        name,
        status="ready",
        python_version=python,
        packages_json=json.dumps(packages, sort_keys=True),
        env_path=env_path,
        size_bytes=size_bytes,
        installed_at=utcnow(),
        error_message=None,
    )


def fail_install(engine: Engine, name: str, message: str) -> None:
    """Mark an install as broken with a reason."""
    save(engine, name, status="broken", error_message=message)


def remove(engine: Engine, name: str) -> None:
    """Reset a runtime to not installed."""
    save(
        engine,
        name,
        status="not_installed",
        python_version=None,
        packages_json=None,
        env_path=None,
        installed_at=None,
        size_bytes=None,
        error_message=None,
    )


def find_by_install(engine: Engine, install_id: str) -> RuntimeRecord | None:
    """Return the runtime row of an install id."""
    with Session(engine) as session:
        return session.exec(select(RuntimeRecord).where(RuntimeRecord.install_id == install_id)).first()
