"""The platform abstraction of model downloads: one provider per place files can come from.

Providers are stateless. `resolve` lists what the platform says about the files of a catalog source without
downloading them; `fetch` streams one file into a `.part`, resuming where the platform allows it.
Docs: 03-local-models/PROVIDERS.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, SecretStr

ProviderName = Literal["huggingface", "kaggle", "github", "url"]
Progress = Callable[[int], None]
ShouldStop = Callable[[], bool]


class SourceSpec(BaseModel):
    """The `source` block of a catalog entry; which fields are used depends on the provider."""

    model_config = ConfigDict(extra="forbid")

    provider: ProviderName
    repo_id: str | None = None  # huggingface
    revision: str | None = None  # huggingface: pinned commit
    owner: str | None = None  # github
    repo: str | None = None  # github
    tag: str | None = None  # github
    handle: str | None = None  # kaggle: owner/notebook/versions/n
    url: str | None = None  # url


@dataclass(frozen=True)
class RemoteFile:
    """One file to download.

    Attributes:
        path: Local relative path inside the model folder.
        remote: Name of the file on the platform (repo path, asset name, notebook output path or URL).
        size: Size in bytes, when the platform says.
        sha256: Checksum, when the platform publishes one.
    """

    path: str
    remote: str
    size: int | None = None
    sha256: str | None = None


class ProviderError(Exception):
    """A download failure with the error code stored on the download row."""

    code: ClassVar[str] = "download_failed"


class ProviderAuthRequired(ProviderError):
    """The platform wants a token and none was given."""

    code = "token_required"


class ProviderAuthRejected(ProviderError):
    """The given token was refused."""

    code = "token_rejected"


class ProviderNotFound(ProviderError):
    """The file or repository is not there any more."""

    code = "not_found"


class NetworkError(ProviderError):
    """A transport failure worth retrying."""

    code = "network_error"


class ModelProvider(ABC):
    """A place models can be downloaded from."""

    name: ClassVar[str]
    token_kind: ClassVar[str | None] = None

    def resolve(self, source: SourceSpec, files: list[RemoteFile], token: SecretStr | None = None) -> list[RemoteFile]:
        """What the platform reports for `files`. Platforms without metadata return them unchanged."""
        return files

    @abstractmethod
    def fetch(
        self,
        source: SourceSpec,
        file: RemoteFile,
        part: Path,
        *,
        token: SecretStr | None,
        on_progress: Progress,
        should_stop: ShouldStop,
    ) -> None:
        """Download one file into `part`, appending to it when resume is possible.

        `on_progress` receives the number of bytes now in `part`. Returns early, without an error, when
        `should_stop()` is true.

        Raises:
            ProviderError: One of the subclasses above.
        """
