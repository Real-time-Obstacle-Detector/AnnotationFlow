"""Key/value access to the `settings` table (user settings and the worker heartbeat)."""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import Engine
from sqlmodel import Session

from app.services.system.models import SettingRow


def get_value(engine: Engine, key: str, default: Any = None) -> Any:
    """Return the JSON-decoded value stored under `key`, or `default`."""
    with Session(engine) as session:
        row = session.get(SettingRow, key)
        return json.loads(row.value_json) if row else default


def get_all(engine: Engine) -> dict[str, Any]:
    """Return every stored setting."""
    from sqlmodel import select

    with Session(engine) as session:
        return {row.key: json.loads(row.value_json) for row in session.exec(select(SettingRow))}


def set_value(engine: Engine, key: str, value: Any) -> None:
    """Insert or replace one setting."""
    with Session(engine) as session:
        session.merge(SettingRow(key=key, value_json=json.dumps(value)))
        session.commit()
