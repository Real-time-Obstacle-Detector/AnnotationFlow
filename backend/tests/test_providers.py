"""LM-02 to LM-04, LM-06: HTTP resume against a local server, source URLs, Hub metadata and the Kaggle subprocess."""

from __future__ import annotations

import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from app.services.models.providers import http, kaggle
from app.services.models.providers.base import (
    ProviderAuthRejected,
    ProviderAuthRequired,
    ProviderError,
    ProviderNotFound,
    RemoteFile,
    SourceSpec,
)

PAYLOAD = bytes(range(256)) * 4096  # 1 MiB


class Handler(BaseHTTPRequestHandler):
    """Serves PAYLOAD; `/norange` ignores Range, `/gated` wants a token."""

    ranges: list[str | None] = []

    def log_message(self, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        if self.path == "/gated" and self.headers.get("Authorization") != "Bearer good":
            self.send_response(401)
            self.end_headers()
            return
        if self.path == "/missing":
            self.send_response(404)
            self.end_headers()
            return
        wanted = self.headers.get("Range")
        Handler.ranges.append(wanted)
        start = int(wanted[6:-1]) if wanted and self.path != "/norange" else 0
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(PAYLOAD) - start))
        self.end_headers()
        self.wfile.write(PAYLOAD[start:])


@pytest.fixture
def server() -> Iterator[str]:
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    Handler.ranges = []
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


class LocalProvider(http.HttpProvider):
    """The HTTP download logic pointed at the test server."""

    name = "url"

    def url_for(self, source: SourceSpec, file: RemoteFile) -> str:
        return file.remote


def fetch(url: str, part: Path, token: str | None = None, stop_after: int | None = None) -> list[int]:
    seen: list[int] = []
    LocalProvider().fetch(
        SourceSpec(provider="url"),
        RemoteFile("f.bin", url, len(PAYLOAD)),
        part,
        token=SecretStr(token) if token else None,
        on_progress=seen.append,
        should_stop=lambda: stop_after is not None and bool(seen) and seen[-1] >= stop_after,
    )
    return seen


def test_interrupted_download_resumes_with_a_range_request(
    server: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(http, "CHUNK", 64 * 1024)
    part = tmp_path / "f.part"
    fetch(f"{server}/file", part, stop_after=400_000)
    have = part.stat().st_size
    assert 400_000 <= have < len(PAYLOAD)
    fetch(f"{server}/file", part)
    assert part.read_bytes() == PAYLOAD and Handler.ranges == [None, f"bytes={have}-"]


def test_server_without_range_support_restarts_from_zero(server: str, tmp_path: Path) -> None:
    part = tmp_path / "f.part"
    part.write_bytes(b"old junk")
    fetch(f"{server}/norange", part)
    assert part.read_bytes() == PAYLOAD


def test_statuses_become_provider_errors(server: str, tmp_path: Path) -> None:
    with pytest.raises(ProviderAuthRequired):
        fetch(f"{server}/gated", tmp_path / "a.part")
    with pytest.raises(ProviderAuthRejected):
        fetch(f"{server}/gated", tmp_path / "b.part", token="bad")
    fetch(f"{server}/gated", tmp_path / "c.part", token="good")
    with pytest.raises(ProviderNotFound):
        fetch(f"{server}/missing", tmp_path / "d.part")


def test_source_urls_and_https_only() -> None:
    github = SourceSpec(provider="github", owner="o", repo="r", tag="v1")
    assert (
        http.GitHubReleaseProvider().url_for(github, RemoteFile("a.pt", "a.pt"))
        == "https://github.com/o/r/releases/download/v1/a.pt"
    )
    hub = SourceSpec(provider="huggingface", repo_id="o/m", revision="abc")
    assert (
        http.HuggingFaceProvider().url_for(hub, RemoteFile("c.json", "c.json"))
        == "https://huggingface.co/o/m/resolve/abc/c.json"
    )
    with pytest.raises(ProviderError):
        http.UrlProvider().url_for(SourceSpec(provider="url"), RemoteFile("a", "http://insecure/a"))


def test_hub_metadata_gives_size_and_lfs_checksum(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/models/o/m/paths-info/abc"
        return httpx.Response(
            200,
            json=[
                {"path": "config.json", "size": 10, "type": "file"},
                {"path": "w.safetensors", "size": 5, "type": "file", "lfs": {"oid": "ab" * 32, "size": 99}},
            ],
        )

    monkeypatch.setattr(http, "_client", lambda: httpx.Client(transport=httpx.MockTransport(handler)))
    source = SourceSpec(provider="huggingface", repo_id="o/m", revision="abc")
    files = [RemoteFile("config.json", "config.json"), RemoteFile("w.safetensors", "w.safetensors")]
    found = http.HuggingFaceProvider().resolve(source, files)
    assert [(f.size, f.sha256) for f in found] == [(10, None), (99, "ab" * 32)]


class ScriptedKaggle(kaggle.KaggleProvider):
    """Replaces the kagglehub subprocess with a tiny script that reports what it was given."""

    def __init__(self, script: str) -> None:
        self.script = script
        self.commands: list[list[str]] = []

    def command(self, handle: str, remote: str, destination: Path) -> list[str]:
        command = [sys.executable, "-c", self.script, str(destination)]
        self.commands.append(command)
        return command


def run_kaggle(provider: ScriptedKaggle, part: Path, token: str | None = None) -> None:
    provider.fetch(
        SourceSpec(provider="kaggle", handle="o/n/versions/1"),
        RemoteFile("best.pt", "weights/best.pt"),
        part,
        token=SecretStr(token) if token else None,
        on_progress=lambda _n: None,
        should_stop=lambda: False,
    )


def test_kaggle_token_goes_to_the_child_environment_only(tmp_path: Path) -> None:
    script = "import os,sys,pathlib; pathlib.Path(sys.argv[1]).write_text(os.environ['KAGGLE_API_TOKEN'])"
    provider = ScriptedKaggle(script)
    part = tmp_path / "best.pt.part"
    run_kaggle(provider, part, token="KGAT_secretvalue")
    assert part.read_text() == "KGAT_secretvalue"
    assert "KGAT_secretvalue" not in " ".join(provider.commands[0])
    import os

    assert os.environ.get("KAGGLE_API_TOKEN") != "KGAT_secretvalue"


@pytest.mark.parametrize(("code", "error"), [(3, ProviderAuthRequired), (4, ProviderNotFound)])
def test_kaggle_exit_codes(tmp_path: Path, code: int, error: type[ProviderError]) -> None:
    with pytest.raises(error):
        run_kaggle(ScriptedKaggle(f"raise SystemExit({code})"), tmp_path / "x.part")
