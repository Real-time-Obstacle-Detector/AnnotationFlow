"""API contract of the jobs service (see docs: 10-backend/JOBS-API)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.pipeline.definition import SourceRef, StageSpec
from app.pipeline.planner import PlanResult

__all__ = ["JobCreated", "JobOut", "JobRequest", "PlanResult", "RetryRequest", "RoboflowSecrets"]


class RoboflowSecrets(BaseModel):
    """The optional secrets block of `POST /jobs`. The key is moved out before anything is stored."""

    api_key: str | None = Field(default=None, repr=False)


class JobRequest(BaseModel):
    """Body of `POST /jobs/plan` and `POST /jobs`: a definition, or a preset plus a source."""

    version: int = 1
    name: str | None = None
    source: SourceRef | None = None
    stages: list[StageSpec] = Field(default_factory=list)
    preset_id: str | None = None
    roboflow: RoboflowSecrets | None = None


class RetryRequest(BaseModel):
    """Optional body of `POST /jobs/{id}/retry` to supply a run-time key again."""

    roboflow: RoboflowSecrets | None = None


class JobCreated(BaseModel):
    """Response of `POST /jobs` and `POST /jobs/{id}/retry`."""

    job_id: str
    status: str


class JobProgress(BaseModel):
    """Latest progress of a running job."""

    done: int
    total: int


class JobOut(BaseModel):
    """Response of `GET /jobs/{id}` and list items."""

    id: str
    status: str
    stage: str | None = None
    progress: JobProgress | None = None
    attempt: int = 0
    retry_of: str | None = None
    definition: dict[str, Any]
    plan: dict[str, Any] | None = None
    summary: dict[str, Any] | None = None
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None


class CancelOut(BaseModel):
    """Response of `POST /jobs/{id}/cancel`."""

    status: str
