"""API contract of the catalog endpoints (docs: 03-local-models/API)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from app.services.models.catalog.schema import Metric, Publisher, Resources

CatalogState = Literal["not_downloaded", "partial", "ready", "broken", "missing"]


class LicenseOut(BaseModel):
    """Licence badge."""

    spdx: str
    url: str
    note: str
    group: Literal["permissive", "agpl", "other"]


class ByteProgress(BaseModel):
    """How much of a model is on disk."""

    bytes_done: int
    bytes_total: int


class CatalogItem(BaseModel):
    """One row of the model browser."""

    id: str
    name: str
    family: str
    task: str
    summary: str
    publisher: Publisher
    license: LicenseOut
    runtime: str
    platform: str
    size_bytes: int
    class_count: int
    tier: Literal["light", "medium", "heavy"] | None
    state: CatalogState
    progress: ByteProgress | None = None
    requires_token: str | None = None
    model_id: str | None = None


class CatalogList(BaseModel):
    """Response of `GET /models/catalog`."""

    items: list[CatalogItem]
    page: int
    page_size: int
    total: int
    total_pages: int


class FileOut(BaseModel):
    """One file of a model."""

    path: str
    size: int
    sha256: str


class CatalogCard(CatalogItem):
    """Response of `GET /models/catalog/{id}`."""

    source_url: str
    format: str
    classes: list[str]
    metrics: list[Metric]
    resources: Resources
    files: list[FileOut]
    runtime_status: str
    license_accepted_at: str | None = None
    download_id: str | None = None
    download_status: str | None = None


class ClassesOut(BaseModel):
    """Response of `GET /models/catalog/{id}/classes`.

    `open` models have no fixed names; `suggestions` offers lists to start from.
    """

    kind: Literal["closed", "open"] = "closed"
    names: list[str]
    suggestions: dict[str, list[str]] = {}
