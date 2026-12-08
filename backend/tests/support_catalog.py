"""A temporary catalog and an in-memory provider for download tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from app.services.models.providers.base import (
    ModelProvider,
    NetworkError,
    Progress,
    ProviderAuthRejected,
    RemoteFile,
    ShouldStop,
    SourceSpec,
)

SOURCE_URL = "https://example.test/model"


def entry(catalog_id: str, files: dict[str, bytes], **extra: Any) -> dict[str, Any]:
    """A pinned catalog entry whose files are the given bytes."""
    return {
        "id": catalog_id,
        "name": f"Test {catalog_id}",
        "family": "yolo",
        "summary": "A test model.",
        "publisher": {"name": "Tests", "logo": "github"},
        "license": {"spdx": "Apache-2.0", "url": "https://example.test/license"},
        "format": "onnx",
        "source": {"provider": "url"},
        "source_url": SOURCE_URL,
        "files": [
            {"path": name, "remote": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in files.items()
        ],
        "primary": next(iter(files)),
        "classes": ["person", "stairs"],
        "output": {"layout": "yolo_v8"},
        "input": {"size": [64, 64]},
        **extra,
    }


def write_catalog(path: Path, *entries: dict[str, Any]) -> Path:
    path.write_text(json.dumps({"schema_version": 1, "models": list(entries)}))
    return path


class FakeProvider(ModelProvider):
    """Serves bytes from memory, in small chunks; can fail, corrupt or call a hook part way."""

    name = "url"

    def __init__(self, files: dict[str, bytes], chunk: int = 4) -> None:
        self.files = files
        self.chunk = chunk
        self.network_failures = 0
        self.corrupt = 0
        self.token_wanted: str | None = None
        self.seen_tokens: list[str | None] = []
        self.starts: list[int] = []
        self.hook: Any = None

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
        value = token.get_secret_value() if token else None
        self.seen_tokens.append(value)
        if self.token_wanted is not None and value != self.token_wanted:
            raise ProviderAuthRejected(f"bad token {value}")
        data = self.files[file.remote]
        if self.corrupt:
            self.corrupt -= 1
            data = b"x" * len(data)
        have = part.stat().st_size if part.is_file() else 0
        self.starts.append(have)
        part.parent.mkdir(parents=True, exist_ok=True)
        with part.open("ab") as handle:
            while have < len(data):
                handle.write(data[have : have + self.chunk])
                handle.flush()
                have = min(have + self.chunk, len(data))
                on_progress(have)
                if self.network_failures:
                    self.network_failures -= 1
                    raise NetworkError("flaky")
                if self.hook:
                    self.hook()
                if should_stop():
                    return
