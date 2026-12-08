"""Persistence model of runtime environments (D24): one uv env per runtime."""

from __future__ import annotations

from datetime import datetime

from sqlmodel import Field, SQLModel


class RuntimeRecord(SQLModel, table=True):
    """Installed state of one runtime env (`rt-onnx`, `rt-torch`, `rt-tf`, `rt-transformers`)."""

    __tablename__ = "runtimes"

    name: str = Field(primary_key=True)
    status: str = "not_installed"
    python_version: str | None = None
    packages_json: str | None = None
    env_path: str | None = None
    installed_at: datetime | None = None
    size_bytes: int | None = None
    accelerator: str | None = None
    install_id: str | None = None
    error_message: str | None = None
