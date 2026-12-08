"""API contract of downloads (docs: 03-local-models/API)."""

from __future__ import annotations

from pydantic import BaseModel, SecretStr


class StartRequest(BaseModel):
    """Body of `POST /downloads`. The token is used once and never stored."""

    catalog_id: str
    accept_license: bool = False
    token: SecretStr | None = None


class ResumeRequest(BaseModel):
    """Body of `POST /downloads/{id}/resume`."""

    token: SecretStr | None = None


class CancelRequest(BaseModel):
    """Body of `POST /downloads/{id}/cancel`."""

    delete_partial: bool = True


class StartOut(BaseModel):
    """Response of `POST /downloads` and `resume`."""

    download_id: str
    status: str
    resumed: bool = False


class ModelDownloadOut(BaseModel):
    """One download."""

    id: str
    catalog_id: str
    name: str
    status: str
    bytes_done: int
    bytes_total: int | None
    files_done: int
    files_total: int
    error_code: str | None = None
    needs_token: bool = False
    created_at: str
    updated_at: str


class DownloadList(BaseModel):
    """Response of `GET /downloads`."""

    items: list[ModelDownloadOut]
