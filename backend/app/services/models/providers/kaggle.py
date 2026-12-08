"""Kaggle notebook outputs through `kagglehub`, one subprocess per file.

Kaggle gives no byte-level resume here, so a paused file starts again; finished files are kept.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from pydantic import SecretStr

from app.services.models.providers.base import (
    ModelProvider,
    NetworkError,
    Progress,
    ProviderAuthRejected,
    ProviderAuthRequired,
    ProviderNotFound,
    RemoteFile,
    ShouldStop,
    SourceSpec,
)

BACKEND_DIR = Path(__file__).resolve().parents[4]
POLL_S = 0.5


def child_env(cache_dir: Path, token: SecretStr | None) -> dict[str, str]:
    """Environment of the fetch process: its own cache, and the token only if one was given."""
    env = {**os.environ, "KAGGLEHUB_CACHE": str(cache_dir), "PYTHONUNBUFFERED": "1"}
    if token is not None:
        env["KAGGLE_API_TOKEN"] = token.get_secret_value()
    return env


class KaggleProvider(ModelProvider):
    """Files of a pinned Kaggle notebook version."""

    name = "kaggle"
    token_kind = "kaggle"

    def command(self, handle: str, remote: str, destination: Path) -> list[str]:
        """The subprocess command line (the token is never part of it)."""
        return [sys.executable, "-m", "app.services.models.providers.kaggle_fetch", handle, remote, str(destination)]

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
        """Run the fetch process, killing it when the user pauses or cancels."""
        part.parent.mkdir(parents=True, exist_ok=True)
        if file.size is not None and part.is_file() and part.stat().st_size == file.size:
            on_progress(file.size)
            return
        cache = part.parent / ".kaggle-cache"
        process = subprocess.Popen(
            self.command(str(source.handle), file.remote, part),
            cwd=BACKEND_DIR,
            env=child_env(cache, token),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        while True:
            try:
                code = process.wait(timeout=POLL_S)
                break
            except subprocess.TimeoutExpired:
                if should_stop():
                    process.kill()
                    process.wait()
                    return
        if code == 3:
            error = ProviderAuthRejected if token is not None else ProviderAuthRequired
            raise error(f"Kaggle refused access to {source.handle}.")
        if code == 4:
            raise ProviderNotFound(f"{file.remote} is not in {source.handle}.")
        if code != 0 or not part.is_file():
            raise NetworkError("The Kaggle download failed.")
        on_progress(part.stat().st_size)
