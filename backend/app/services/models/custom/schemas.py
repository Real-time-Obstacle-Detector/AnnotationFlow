"""API contract of the custom-model endpoints (docs: 04-custom-models/API.md)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.services.models.runtimes.schemas import RuntimeStatusName

ModelState = Literal["ready", "broken", "missing", "copying", "partial"]


class TensorFact(BaseModel):
    """One input or output tensor of a model file."""

    name: str
    shape: list[int | str | None] = Field(default_factory=list)
    dtype: str | None = None
    quantization: list[float] | None = None


class Facts(BaseModel):
    """What could be read from the file."""

    inputs: list[TensorFact] = Field(default_factory=list)
    outputs: list[TensorFact] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)
    classes: list[str] = Field(default_factory=list)


class AdapterSummary(BaseModel):
    """What the trust dialog shows about an `adapter.py`."""

    path: str
    sha256: str
    size_bytes: int
    first_lines: list[str]
    total_lines: int


class InspectRequest(BaseModel):
    """Body of `POST /models/custom/inspect`."""

    path: str
    framework_hint: str | None = Field(default=None, description="Framework tile the user picked, or null to detect.")
    adapter_path: str | None = Field(default=None, description="`adapter.py` of a PyTorch (custom code) model.")
    deep: bool = Field(
        default=False,
        description="The user agreed to load pickled checkpoints in the runtime to read class names.",
    )


class Confidence(BaseModel):
    """How sure the detection is."""

    format: Literal["certain", "likely"]
    layout: Literal["certain", "likely", "unknown"]


class InspectOut(BaseModel):
    """Response of `POST /models/custom/inspect`."""

    format: str
    runtime: str
    runtime_status: RuntimeStatusName
    facts: Facts
    suggested_spec: dict[str, Any]
    confidence: Confidence
    layout_reason: str = ""
    warnings: list[str] = Field(default_factory=list)
    adapter: AdapterSummary | None = None
    can_probe: bool = Field(default=False, description="Class names can be read if the user agrees (`deep`).")
    needs_code_trust: bool = Field(default=False, description="Registering needs `trust_code`.")


class AdapterTrust(BaseModel):
    """The user's confirmation of an adapter: its hash and the ticked box."""

    sha256: str
    confirmed: bool


class RegisterRequest(BaseModel):
    """Body of `POST /models/custom`."""

    path: str
    link_mode: Literal["copy", "link"] = "copy"
    spec: dict[str, Any] = Field(description="A `ModelSpec` (model.yaml v1) as JSON.")
    adapter_path: str | None = None
    adapter_trust: AdapterTrust | None = None
    trust_code: bool = Field(default=False, description="The user trusts a file whose loading can run code.")


class RegisterOut(BaseModel):
    """Response of `POST /models/custom`."""

    model_id: str
    state: ModelState


class ModelOut(BaseModel):
    """One registered model, as listed under "My models"."""

    id: str
    origin: str
    catalog_id: str | None = None
    name: str
    format: str | None
    runtime: str | None
    runtime_status: RuntimeStatusName | None = None
    classes: list[str]
    storage: Literal["copy", "link"] | None
    state: ModelState
    state_reason: str | None = None
    path: str | None
    size_bytes: int | None
    has_adapter: bool = False
    notes: str = ""
    added_at: str
    last_used_at: str | None = None


class ModelList(BaseModel):
    """Response of `GET /models/installed`."""

    items: list[ModelOut]


class VerifyRequest(BaseModel):
    """Body of `POST /models/{id}/verify`."""

    accept_changes: bool = Field(default=False, description="Re-pin the hashes of files that changed on disk.")
    adapter_trust: AdapterTrust | None = None
    trust_code: bool = False


class FsEntry(BaseModel):
    """One entry of a folder listing."""

    name: str
    kind: Literal["file", "dir"]
    size: int | None = None
    looks_like: str | None = None


class FsListing(BaseModel):
    """Response of `GET /fs/list`."""

    path: str
    parent: str | None
    entries: list[FsEntry]


class SpecParseOut(BaseModel):
    """Response of `POST /models/custom/spec/parse`."""

    spec: dict[str, Any]


class SpecBody(BaseModel):
    """A `ModelSpec` as JSON, read or replaced."""

    spec: dict[str, Any]


class ModelUploadOut(BaseModel):
    """Where an uploaded model file was staged."""

    path: str
    size_bytes: int
