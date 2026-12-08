"""The two ONNX weight files of the privacy engine: where they come from, download and integrity.

Weights are tiny (under 1 MB each) and live in `<models dir>/opencv/`. They are fetched on
first use, only after the caller confirms through the API. No checksum is pinned in the
code because none was verified at the source: the sha256 of the downloaded file is
recorded in `privacy-models.json` next to the weights the first time (trust on first use)
and every later check compares against that record. Set `PINNED_SHA256` once a hash has been
verified at the source.
Sources (licences from the OpenCV Zoo model READMEs):
* face: https://huggingface.co/opencv/face_detection_yunet (MIT)
* plate: https://huggingface.co/opencv/license_plate_detection_yunet (Apache-2.0)
"""

from __future__ import annotations

import hashlib
import json
import threading
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from app.core.config import Settings
from app.core.timeutil import iso_z, utcnow

Target = Literal["face", "plate"]
State = Literal["ready", "not_downloaded", "downloading", "corrupt", "error"]
MAX_MODEL_BYTES = 50 * 1024 * 1024
CHUNK = 64 * 1024
MANIFEST = "privacy-models.json"


@dataclass(frozen=True)
class ModelSpec:
    """Static description of one privacy model."""

    target: Target
    model_id: str
    title: str
    filename: str
    url: str
    source_page: str
    license: str


SPECS: dict[Target, ModelSpec] = {
    "face": ModelSpec(
        "face",
        "yunet-face",
        "YuNet face detector",
        "face_detection_yunet_2023mar.onnx",
        "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
        "https://huggingface.co/opencv/face_detection_yunet",
        "MIT",
    ),
    "plate": ModelSpec(
        "plate",
        "lpd-yunet-plate",
        "LPD-YuNet licence-plate detector",
        "license_plate_detection_lpd_yunet_2023mar.onnx",
        "https://huggingface.co/opencv/license_plate_detection_yunet/resolve/main/"
        "license_plate_detection_lpd_yunet_2023mar.onnx",
        "https://huggingface.co/opencv/license_plate_detection_yunet",
        "Apache-2.0",
    ),
}
PINNED_SHA256: dict[str, str] = {}

Fetcher = Callable[[str], Iterator[bytes]]
_lock = threading.Lock()
_status: dict[str, tuple[State, str | None]] = {}


def models_dir(settings: Settings) -> Path:
    """Return the folder that holds the weights."""
    return settings.effective_models_dir / "opencv"


def model_path(settings: Settings, target: Target) -> Path:
    """Return the expected path of a model file."""
    return models_dir(settings) / SPECS[target].filename


def read_manifest(settings: Settings) -> dict[str, dict[str, object]]:
    """Return the recorded hashes (empty when nothing was downloaded yet)."""
    try:
        data = json.loads((models_dir(settings) / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def file_sha256(path: Path) -> str:
    """Return the sha256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def recorded_sha256(settings: Settings, target: Target) -> str | None:
    """Return the recorded (or pinned) hash of a model."""
    spec = SPECS[target]
    return (
        PINNED_SHA256.get(spec.model_id)
        or str(read_manifest(settings).get(spec.model_id, {}).get("sha256") or "")
        or None
    )


def model_state(settings: Settings, target: Target) -> tuple[State, str | None]:
    """Return `(state, error)` of a model: ready, not downloaded, downloading, corrupt or error."""
    with _lock:
        live = _status.get(target)
    if live is not None and live[0] in ("downloading", "error"):
        return live
    path = model_path(settings, target)
    if not path.is_file():
        return "not_downloaded", None
    expected = recorded_sha256(settings, target)
    if expected and file_sha256(path) != expected:
        return "corrupt", "The file does not match its recorded sha256; download it again."
    return "ready", None


def _http_fetch(url: str) -> Iterator[bytes]:
    """Stream a URL in chunks (generic client name, no credentials)."""
    request = urllib.request.Request(url, headers={"User-Agent": "AnnotationFlow"})  # noqa: S310 - fixed https URLs
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        while chunk := response.read(CHUNK):
            yield chunk


def download(settings: Settings, target: Target, fetch: Fetcher | None = None) -> None:
    """Download one model, record its sha256 on first download and replace the file atomically.

    Errors are stored as the model state instead of raised, so a background task never dies silently.
    """
    spec = SPECS[target]
    with _lock:
        _status[target] = ("downloading", None)
    folder = models_dir(settings)
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / f"{spec.filename}.part"
    try:
        digest, size = hashlib.sha256(), 0
        with partial.open("wb") as handle:
            for chunk in (fetch or _http_fetch)(spec.url):
                size += len(chunk)
                if size > MAX_MODEL_BYTES:
                    raise ValueError("the download is larger than expected")
                digest.update(chunk)
                handle.write(chunk)
        if size == 0:
            raise ValueError("the download was empty")
        expected = PINNED_SHA256.get(spec.model_id)
        if expected and digest.hexdigest() != expected:
            raise ValueError("the file does not match the pinned sha256")
        manifest = read_manifest(settings)
        previous = manifest.get(spec.model_id, {}).get("sha256")
        if previous and previous != digest.hexdigest():
            raise ValueError(
                "the file at the source changed since the first download; delete the old file to accept it"
            )
        partial.replace(model_path(settings, target))
        manifest[spec.model_id] = {
            "filename": spec.filename,
            "url": spec.url,
            "license": spec.license,
            "bytes": size,
            "sha256": digest.hexdigest(),
            "downloaded_at": iso_z(utcnow()),
        }
        (folder / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        with _lock:
            _status.pop(target, None)
    except Exception as error:  # network, disk or integrity problems all end up as a state
        partial.unlink(missing_ok=True)
        with _lock:
            _status[target] = ("error", str(error))


def clear_status() -> None:
    """Forget in-memory download states (used by tests)."""
    with _lock:
        _status.clear()
