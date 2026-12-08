"""API contract of the system endpoints: health, system info and settings."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HealthOut(BaseModel):
    """Response of `GET /health`."""

    status: Literal["ok"] = "ok"
    version: str
    db: Literal["ok", "error"]
    worker: Literal["alive", "down"]


class GpuInfo(BaseModel):
    """One GPU as far as it can be detected."""

    vendor: str
    name: str
    memory_mb: int | None = None


class RuntimeStatus(BaseModel):
    """Install state of one runtime env as reported by `/system/info`."""

    installed: bool
    providers: list[str] | None = None


class SystemInfoOut(BaseModel):
    """Response of `GET /system/info`."""

    os: str
    arch: str
    cpu_cores: int
    ram_total_mb: int
    ram_free_mb: int
    gpus: list[GpuInfo]
    accelerators: list[str]
    runtimes: dict[str, RuntimeStatus]


class SettingsOut(BaseModel):
    """Response of `GET /settings` and `PATCH /settings`."""

    models_dir: str
    max_pipeline_workers: int
    default_device: str
    keep_intermediates: bool


class SettingsPatch(BaseModel):
    """Body of `PATCH /settings`; every field is optional."""

    models_dir: str | None = None
    max_pipeline_workers: int | None = Field(default=None, ge=1, le=16)
    default_device: Literal["auto", "cpu", "mps", "cuda"] | None = None
    keep_intermediates: bool | None = None
