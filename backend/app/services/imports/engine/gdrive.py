"""Google Drive public links through `gdown` (D40: no OAuth, "Anyone with the link" only).

`classify_url` recognises file and folder share links. `GdownDownloader` wraps the
two gdown calls the import needs; tests install a fake with `set_downloader` so no
network is used. Folder downloads are resumable (`resume=True`, `retries=3`) and a
background watcher reports bytes and files done while gdown works.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol
from urllib.parse import parse_qs, urlparse

_ID = r"[A-Za-z0-9_-]{10,}"
_FILE_PATH = re.compile(rf"/file/(?:u/\d+/)?d/({_ID})")
_FOLDER_PATH = re.compile(rf"/drive/(?:u/\d+/)?folders/({_ID})")
_DRIVE_HOSTS = {"drive.google.com", "docs.google.com", "drive.usercontent.google.com"}


class GdriveInvalidUrl(ValueError):
    """The text is not a Google Drive file or folder link."""


class GdriveError(Exception):
    """A Drive download failed.

    Attributes:
        code: `gdrive_not_public`, `gdrive_folder_too_large` or `gdrive_unreachable`.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class GdriveLink:
    """A classified share link."""

    kind: Literal["file", "folder"]
    drive_id: str
    url: str


def classify_url(url: str) -> GdriveLink:
    """Classify a Drive share link as a file or a folder.

    Raises:
        GdriveInvalidUrl: If the host or the path is not a Drive file or folder link.
    """
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or parsed.hostname not in _DRIVE_HOSTS:
        raise GdriveInvalidUrl("Paste a drive.google.com file or folder link.")
    if match := _FOLDER_PATH.search(parsed.path):
        return GdriveLink("folder", match.group(1), f"https://drive.google.com/drive/folders/{match.group(1)}")
    if match := _FILE_PATH.search(parsed.path):
        return GdriveLink("file", match.group(1), f"https://drive.google.com/file/d/{match.group(1)}/view")
    identifier = parse_qs(parsed.query).get("id", [""])[0]
    if re.fullmatch(_ID, identifier):
        return GdriveLink("file", identifier, f"https://drive.google.com/file/d/{identifier}/view")
    raise GdriveInvalidUrl("The link does not point to a Drive file or folder.")


class Downloader(Protocol):
    """What the import task needs from a Drive client."""

    def list_folder(self, url: str) -> list[str]:
        """Return the relative paths of the files in a public folder without downloading them."""
        ...

    def download_folder(self, url: str, output: Path) -> list[Path]:
        """Download a public folder into `output` (resumable) and return the local files."""
        ...

    def download_file(self, url: str, output: Path) -> Path | None:
        """Download a public file into the folder `output` and return its path, or `None` on failure."""
        ...


class GdownDownloader:
    """`Downloader` backed by the `gdown` package."""

    def list_folder(self, url: str) -> list[str]:
        """List the files of a public folder (`skip_download=True`)."""
        import gdown

        try:
            entries = gdown.download_folder(url=url, quiet=True, use_cookies=False, skip_download=True)
        except Exception as error:
            raise translate_error(error) from error
        if not entries:
            raise GdriveError("gdrive_not_public", NOT_PUBLIC_MESSAGE)
        return [str(getattr(entry, "path", entry)) for entry in entries]

    def download_folder(self, url: str, output: Path) -> list[Path]:
        """Download a public folder with resume and three retries per file."""
        import gdown

        try:
            result = gdown.download_folder(
                url=url, output=str(output), quiet=True, use_cookies=False, resume=True, retries=3
            )
        except Exception as error:
            raise translate_error(error) from error
        if not result:
            raise GdriveError("gdrive_not_public", NOT_PUBLIC_MESSAGE)
        return [Path(str(item)) for item in result]

    def download_file(self, url: str, output: Path) -> Path | None:
        """Download one public file; `url` is the normalised `/file/d/<id>/view` link."""
        import gdown

        output.mkdir(parents=True, exist_ok=True)
        try:
            result = gdown.download(
                url=url, output=str(output) + "/", quiet=True, use_cookies=False, resume=True, retries=3
            )
        except Exception as error:
            raise translate_error(error) from error
        return Path(result) if isinstance(result, str) else None


NOT_PUBLIC_MESSAGE = (
    "Google Drive refused the download. Share the file or folder as 'Anyone with the link', "
    "or share a ZIP file instead."
)


def translate_error(error: Exception) -> Exception:
    """Map a gdown or network exception to a `GdriveError`."""
    from gdown.exceptions import FileURLRetrievalError

    text = str(error).lower()
    if isinstance(error, GdriveError):
        return error
    if isinstance(error, FileURLRetrievalError) or "permission" in text or "anyone with the link" in text:
        return GdriveError("gdrive_not_public", NOT_PUBLIC_MESSAGE)
    if "maximum" in text or "limit" in text:
        return GdriveError(
            "gdrive_folder_too_large", f"Drive refused a folder this large ({error}). Share a ZIP file instead."
        )
    return GdriveError("gdrive_unreachable", f"Google Drive could not be reached: {error}")


_downloader: Downloader = GdownDownloader()


def get_downloader() -> Downloader:
    """Return the active downloader."""
    return _downloader


def set_downloader(downloader: Downloader) -> None:
    """Replace the downloader (tests install a fake)."""
    global _downloader
    _downloader = downloader


def folder_usage(path: Path) -> tuple[int, int]:
    """Return `(file_count, total_bytes)` under `path`."""
    count = total = 0
    if path.is_dir():
        for item in path.rglob("*"):
            if item.is_file():
                count += 1
                try:
                    total += item.stat().st_size
                except OSError:
                    continue
    return count, total


class ProgressWatcher:
    """Polls a download folder and reports `(files_done, bytes_done)` every `interval` seconds."""

    def __init__(self, folder: Path, report: Callable[[int, int], None], interval: float = 1.0) -> None:
        self._folder = folder
        self._report = report
        self._interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="gdrive-progress")

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self._report(*folder_usage(self._folder))

    def __enter__(self) -> ProgressWatcher:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
