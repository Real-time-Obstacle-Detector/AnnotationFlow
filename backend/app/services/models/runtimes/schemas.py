"""API contract of the runtimes endpoints (docs: 05-model-wrappers/API.md)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

RuntimeStatusName = Literal["missing", "installing", "ready", "broken"]


class RuntimeOut(BaseModel):
    """One runtime env and its state."""

    name: str
    title: str
    status: RuntimeStatusName
    formats: list[str]
    python: str | None = None
    size_bytes: int | None = None
    packages: dict[str, str] | None = None
    devices: list[str] | None = None
    install_size_estimate_mb: int | None = None
    accelerator: str | None = None
    error: str | None = None
    install_id: str | None = None


class RuntimeList(BaseModel):
    """Response of `GET /runtimes`."""

    items: list[RuntimeOut]


class InstallRequest(BaseModel):
    """Body of `POST /runtimes/{name}/install`: the user's confirmation, plus the accelerator to install for."""

    accelerator: Literal["auto", "cpu", "cuda"] = "auto"


class InstallAccepted(BaseModel):
    """Response of `POST /runtimes/{name}/install`."""

    job_id: str
    events_url: str


class HostOut(BaseModel):
    """One running model host."""

    host_id: str
    runtime: str
    model_id: str
    pid: int
    device: str | None = None
    rss_mb: int | None = None
    idle_s: float | None = None


class HostList(BaseModel):
    """Response of `GET /runtimes/hosts`."""

    items: list[HostOut]
