"""Schema of `catalog.json`: the reviewed list of ready-made models (docs: 03-local-models/CATALOG).

An entry is only shown when it is `active` and every file is pinned with a size and sha256.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.services.models.providers.base import SourceSpec
from app.shared.model_spec import FORMAT_RUNTIME, InputSpec, ModelFormat, OutputSpec

TO_PIN = "TO-PIN"
PERMISSIVE = ("Apache-2.0", "MIT", "BSD-3-Clause")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Publisher(_Strict):
    """Who made the model."""

    name: str
    logo: str


class License(_Strict):
    """Licence shown as a badge and accepted before the download (D13)."""

    spdx: str
    url: str
    note: str = ""

    @property
    def group(self) -> Literal["permissive", "agpl", "other"]:
        """Filter and badge group."""
        if self.spdx.startswith("AGPL"):
            return "agpl"
        return "permissive" if self.spdx in PERMISSIVE else "other"


class CatalogFile(_Strict):
    """One pinned file."""

    path: str
    remote: str
    size: int = 0
    sha256: str = TO_PIN


class Metric(_Strict):
    """A published accuracy figure with its source."""

    dataset: str
    map50_95: float | None = None
    map50: float | None = None
    precision: float | None = None
    recall: float | None = None
    source: str


class Resources(_Strict):
    """Numbers shown on the card. RAM and CPU time are only set when measured (`scripts/bench_model.py`)."""

    params_m: float | None = None
    est_ram_mb: int | None = None
    est_cpu_ms: float | None = None
    measured_on: str | None = None


class CatalogEntry(_Strict):
    """One ready-made model."""

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]*$")
    name: str
    family: str
    task: Literal["detect", "open_vocab_detect", "segment_assist"] = "detect"
    summary: str
    publisher: Publisher
    license: License
    format: ModelFormat
    source: SourceSpec
    source_url: str
    files: list[CatalogFile] = Field(min_length=1)
    primary: str = Field(default=".", description="File the runner loads; '.' for a model folder.")
    classes: list[str] = Field(default_factory=list)
    input: InputSpec | None = None
    output: OutputSpec | None = None
    variant: str | None = None
    metrics: list[Metric] = Field(default_factory=list)
    resources: Resources = Field(default_factory=Resources)
    requires_token: Literal["huggingface", "kaggle"] | None = None
    status: Literal["planned", "active", "deprecated"] = "active"

    @model_validator(mode="after")
    def _check(self) -> CatalogEntry:
        """File paths stay inside the model folder and the primary file is one of them."""
        paths = [f.path for f in self.files]
        if len(set(paths)) != len(paths):
            raise ValueError("file paths must be unique")
        if any(p.startswith(("/", "\\")) or ".." in p.split("/") for p in paths):
            raise ValueError("file paths must be relative and stay inside the folder")
        if self.primary != "." and self.primary not in paths:
            raise ValueError("primary must be one of the files")
        return self

    @property
    def runtime(self) -> str:
        """Runtime env that runs this format."""
        return FORMAT_RUNTIME[self.format]

    @property
    def pinned(self) -> bool:
        """Whether every file has a size and checksum, and a closed-set detector has its class names."""
        named = bool(self.classes) or self.task != "detect"
        return named and all(f.sha256 != TO_PIN and f.size > 0 for f in self.files)

    @property
    def visible(self) -> bool:
        """Whether the UI may show it."""
        return self.status == "active" and self.pinned

    @property
    def size_bytes(self) -> int:
        """Total download size."""
        return sum(f.size for f in self.files)

    @property
    def revision(self) -> str:
        """Folder name of one pinned version."""
        source = self.source
        raw = source.revision or source.tag or source.handle or self.files[0].sha256
        return raw.replace("/", "-")[:60]


class Catalog(_Strict):
    """The whole file."""

    schema_version: Literal[1] = 1
    models: list[CatalogEntry]
