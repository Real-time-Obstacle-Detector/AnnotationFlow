"""API contract of the outputs routes (see docs: 13-dataset-output/API)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Format = Literal["yolo", "coco", "voc"]


class OutputFile(BaseModel):
    """One downloadable ZIP."""

    ready: bool
    requested: bool = True
    bytes: int | None = None
    url: str | None = None


class OutputsOut(BaseModel):
    """Response of `GET /jobs/{id}/outputs`."""

    dataset_zip: OutputFile
    visualized_zip: OutputFile
    formats: list[Format] = Field(default_factory=list)
    export_state: Literal["idle", "running", "ready", "failed"] = "idle"
    export_error: str | None = None


class ReExportIn(BaseModel):
    """Body of `POST /jobs/{id}/re-export`. Omitted fields keep the earlier export's choice."""

    formats: list[Format] | None = Field(default=None, min_length=1)
    visualize: bool | None = None
    zip: bool = True
    coco_include_scores: bool | None = None
    voc_one_based: bool | None = None


class ReExportOut(BaseModel):
    """Response of `POST /jobs/{id}/re-export`: follow `GET /jobs/{id}/outputs` until `export_state` is `ready`."""

    job_id: str
    status: str
