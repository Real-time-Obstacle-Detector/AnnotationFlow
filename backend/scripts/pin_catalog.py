"""Fill the `TO-PIN` sizes and checksums of `catalog.json` (task LM-05).

For each unpinned file the checksum the platform publishes is used (Hugging Face LFS, GitHub release digest).
Where none is published the file is downloaded once, hashed and deleted. Hugging Face class names are read from
the pinned `config.json`. Every source URL is printed so the result can be reviewed.

Usage: `PYTHONPATH=. python scripts/pin_catalog.py [--work DIR] [id ...]`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import httpx

from app.services.models.catalog.loader import CATALOG_PATH
from app.services.models.catalog.schema import TO_PIN, CatalogEntry
from app.services.models.providers.base import RemoteFile
from app.services.models.providers.registry import get_provider


def digest(path: Path) -> str:
    """SHA-256 of a file."""
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def github_assets(entry: CatalogEntry) -> dict[str, tuple[int, str | None]]:
    """`{asset: (size, sha256 or None)}` of the pinned release."""
    source = entry.source
    url = f"https://api.github.com/repos/{source.owner}/{source.repo}/releases/tags/{source.tag}"
    assets = httpx.get(url, timeout=30).raise_for_status().json()["assets"]
    return {a["name"]: (a["size"], (a.get("digest") or "").removeprefix("sha256:") or None) for a in assets}


def published_by_url(url: str) -> tuple[int | None, str | None]:
    """Checksum a plain URL still publishes: GitHub release digests and OpenAI CLIP's checksum-named folders."""
    release = re.match(r"https://github\.com/([^/]+)/([^/]+)/releases/download/([^/]+)/(.+)$", url)
    if release:
        owner, repo, tag, asset = release.groups()
        api = f"https://api.github.com/repos/{owner}/{repo}/releases/tags/{tag}"
        for item in httpx.get(api, timeout=30).raise_for_status().json()["assets"]:
            if item["name"] == asset:
                return item["size"], (item.get("digest") or "").removeprefix("sha256:") or None
    named = re.match(r"https://openaipublic\.azureedge\.net/clip/models/([0-9a-f]{64})/", url)
    if named:
        head = httpx.head(url, timeout=30, follow_redirects=True).raise_for_status()
        return int(head.headers["content-length"]), named.group(1)
    return None, None


def pin_entry(raw: dict[str, object], work: Path) -> None:
    """Pin the files (and, for Hub models, the class names) of one raw entry in place."""
    entry = CatalogEntry.model_validate(raw)
    provider = get_provider(entry.source.provider)
    files = [RemoteFile(f.path, f.remote) for f in entry.files]
    known: dict[str, tuple[int | None, str | None]] = {}
    if entry.source.provider == "huggingface":
        known = {f.path: (f.size, f.sha256) for f in provider.resolve(entry.source, files)}
    elif entry.source.provider == "github":
        assets = github_assets(entry)
        known = {f.path: assets[f.remote] for f in files}
    elif entry.source.provider == "url":
        known = {f.path: published_by_url(f.remote) for f in files}

    config: dict[str, object] = {}
    for pinned, file in zip(raw["files"], files, strict=True):  # type: ignore[call-overload]
        size, sha = known.get(file.path, (None, None))
        closed = entry.task == "detect"
        needs_content = closed and file.path == "config.json" and entry.source.provider == "huggingface"
        needs_content = needs_content and not entry.classes
        if pinned.get("sha256", TO_PIN) != TO_PIN and not needs_content:
            continue
        if sha is None or needs_content:
            part = work / entry.id / f"{file.path}.part"
            provider.fetch(
                entry.source,
                RemoteFile(file.path, file.remote, size),
                part,
                token=None,
                on_progress=lambda _n: None,
                should_stop=lambda: False,
            )
            actual = digest(part)
            if sha is not None and actual != sha:
                raise SystemExit(f"{entry.id}/{file.path}: downloaded bytes differ from the published checksum")
            size, sha = part.stat().st_size, actual
            if needs_content:
                config = json.loads(part.read_text())
            part.unlink()
            how = "hashed from a download"
        else:
            how = "published by the platform"
        pinned.update(size=size, sha256=sha)
        print(f"{entry.id}/{file.path}: {size} bytes, {how} ({entry.source_url})", flush=True)
    labels = config.get("id2label")
    if isinstance(labels, dict):
        raw["classes"] = [labels[k] for k in sorted(labels, key=int) if labels[k] != "N/A"]


def main() -> int:
    """Pin the given entries (default: every entry with something missing)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("ids", nargs="*")
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    work = args.work or Path(tempfile.mkdtemp(prefix="af-pin-"))
    document = json.loads(CATALOG_PATH.read_text())
    failed = []
    for raw in document["models"]:
        if args.ids and raw["id"] not in args.ids:
            continue
        try:
            pin_entry(raw, work)
        except Exception as error:  # keep going: one unreachable source must not lose the others
            failed.append(f"{raw['id']}: {error}")
        CATALOG_PATH.write_text(json.dumps(document, indent=1) + "\n")
    shutil.rmtree(work, ignore_errors=True)
    for line in failed:
        print("FAILED", line, file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
