"""API contract of ONNX export (D19)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ExportRequest(BaseModel):
    """Body of `POST /models/{id}/export-onnx`."""

    opset: int | None = Field(default=None, ge=11, le=20)
    imgsz: int | None = Field(default=None, ge=64, le=1536)


class ExportStarted(BaseModel):
    """Response of `POST /models/{id}/export-onnx`."""

    export_id: str


class ExportStatus(BaseModel):
    """Response of `GET /models/exports/{id}`."""

    export_id: str
    status: Literal["running", "completed", "failed"]
    model_id: str | None = Field(default=None, description="The new model once completed.")
    error: str | None = None
