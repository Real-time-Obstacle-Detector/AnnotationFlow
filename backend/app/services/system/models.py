"""Persistence model of the key/value `settings` table (cache dir, worker count, device, ...)."""

from __future__ import annotations

from sqlmodel import Field, SQLModel


class SettingRow(SQLModel, table=True):
    """One persisted setting; the value is JSON."""

    __tablename__ = "settings"

    key: str = Field(primary_key=True)
    value_json: str = "null"
