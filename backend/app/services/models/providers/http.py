"""Providers that stream over HTTPS with `Range` resume: direct URLs, GitHub releases and the Hugging Face Hub.

Hugging Face files are fetched from the Hub's own resolve URL, so pausing, resuming and progress behave the same
for every HTTP source and nothing is cached twice. A token is only ever sent as a request header; httpx drops it
when the Hub redirects to another host.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

import httpx
from pydantic import SecretStr

from app.services.models.providers.base import (
    ModelProvider,
    NetworkError,
    Progress,
    ProviderAuthRejected,
    ProviderAuthRequired,
    ProviderError,
    ProviderNotFound,
    RemoteFile,
    ShouldStop,
    SourceSpec,
)

CHUNK = 1024 * 1024
TIMEOUT = httpx.Timeout(30.0, read=60.0)
HF_ENDPOINT = "https://huggingface.co"


def _client() -> httpx.Client:
    """The HTTP client of every download."""
    return httpx.Client(follow_redirects=True, timeout=TIMEOUT)


def _headers(token: SecretStr | None) -> dict[str, str]:
    """Request headers; identity encoding keeps byte offsets meaningful for resume."""
    headers = {"Accept-Encoding": "identity", "User-Agent": "AnnotationFlow"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token.get_secret_value()}"
    return headers


def raise_for_status(status: int, token: SecretStr | None, what: str) -> None:
    """Turn an HTTP status into the matching provider error."""
    if status in (401, 403):
        if token is None:
            raise ProviderAuthRequired(f"{what} needs a token.")
        raise ProviderAuthRejected(f"The token was refused for {what}.")
    if status == 404:
        raise ProviderNotFound(f"{what} was not found.")
    if status == 429 or status >= 500:
        raise NetworkError(f"The server answered {status} for {what}.")
    if status >= 400:
        raise ProviderError(f"The server answered {status} for {what}.")


class HttpProvider(ModelProvider):
    """Base of providers whose files are plain HTTPS downloads."""

    def url_for(self, source: SourceSpec, file: RemoteFile) -> str:
        """The download URL of one file."""
        raise NotImplementedError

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
        """Stream a file, resuming `part` with a `Range` request when the server honours it."""
        have = part.stat().st_size if part.is_file() else 0
        if file.size is not None and have >= file.size:
            on_progress(have)
            return
        headers = _headers(token)
        if have:
            headers["Range"] = f"bytes={have}-"
        part.parent.mkdir(parents=True, exist_ok=True)
        try:
            with _client() as client, client.stream("GET", self.url_for(source, file), headers=headers) as response:
                if response.status_code == 416:  # nothing left: the checksum decides whether the part is right
                    on_progress(have)
                    return
                raise_for_status(response.status_code, token, file.path)
                if response.status_code != 206:
                    have = 0  # the server ignored the range: start again
                with part.open("ab" if have else "wb") as handle:
                    for chunk in response.iter_bytes(CHUNK):
                        handle.write(chunk)
                        have += len(chunk)
                        on_progress(have)
                        if should_stop():
                            return
        except httpx.HTTPError as error:
            raise NetworkError(f"The connection failed: {type(error).__name__}.") from error
        if file.size is not None and have < file.size:
            raise NetworkError("The connection closed before the file was complete.")


class UrlProvider(HttpProvider):
    """A direct HTTPS link; `file.remote` is the URL."""

    name = "url"

    def url_for(self, source: SourceSpec, file: RemoteFile) -> str:
        """The URL itself, which must be HTTPS."""
        url = file.remote or source.url or ""
        if not url.startswith("https://"):
            raise ProviderError("Only HTTPS downloads are allowed.")
        return url


class GitHubReleaseProvider(HttpProvider):
    """An asset of a GitHub release."""

    name = "github"

    def url_for(self, source: SourceSpec, file: RemoteFile) -> str:
        """`https://github.com/{owner}/{repo}/releases/download/{tag}/{asset}`."""
        return f"https://github.com/{source.owner}/{source.repo}/releases/download/{source.tag}/{quote(file.remote)}"


class HuggingFaceProvider(HttpProvider):
    """Files of a Hub repository at a pinned commit."""

    name = "huggingface"
    token_kind = "huggingface"

    def url_for(self, source: SourceSpec, file: RemoteFile) -> str:
        """The Hub resolve URL of a file at the pinned revision."""
        return f"{HF_ENDPOINT}/{source.repo_id}/resolve/{source.revision}/{quote(file.remote)}"

    def resolve(self, source: SourceSpec, files: list[RemoteFile], token: SecretStr | None = None) -> list[RemoteFile]:
        """Sizes (and LFS sha256) from the Hub's paths-info API."""
        url = f"{HF_ENDPOINT}/api/models/{source.repo_id}/paths-info/{source.revision}"
        try:
            with _client() as client:
                response = client.post(url, data={"paths": [f.remote for f in files]}, headers=_headers(token))
        except httpx.HTTPError as error:
            raise NetworkError(f"The Hub could not be reached: {type(error).__name__}.") from error
        raise_for_status(response.status_code, token, str(source.repo_id))
        known = {item["path"]: item for item in response.json()}
        found = []
        for file in files:
            item = known.get(file.remote)
            if item is None:
                raise ProviderNotFound(f"{file.remote} is not in {source.repo_id}.")
            lfs = item.get("lfs") or {}
            found.append(RemoteFile(file.path, file.remote, lfs.get("size", item.get("size")), lfs.get("oid")))
        return found
