"""API contract of the Roboflow source (see docs: 02-roboflow-workflow/API)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RoboflowConfigOut(BaseModel):
    """Response of `GET /sources/roboflow/config`: `.env` defaults without the key."""

    api_url: str
    api_key_set: bool
    workspace_name: str
    workflow_id: str
    use_cache: bool
    confidence: float


class RoboflowTestIn(BaseModel):
    """Body of `POST /sources/roboflow/test`. Empty fields fall back to `.env`."""

    api_key: str | None = Field(default=None, repr=False)
    workspace_name: str | None = None
    workflow_id: str | None = None
    use_cache: bool | None = None


class RoboflowTestOut(BaseModel):
    """Result of a credentials check."""

    ok: bool
    latency_ms: int
    classes_seen: list[str]
