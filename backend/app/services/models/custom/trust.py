"""Adapter trust (CM-08, security section 2): hash, preview and verify the user's `adapter.py`.

The adapter is arbitrary code. The app never imports it; it hashes it, shows the first lines in the trust dialog and
pins the hash. The runtime host re-checks the hash before importing the file.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from app.core.errors import ApiError

PREVIEW_LINES = 40
MAX_ADAPTER_BYTES = 512 * 1024


def file_sha256(path: Path) -> str:
    """SHA-256 of a file, streamed."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def adapter_summary(path: Path) -> dict[str, object]:
    """What the trust dialog shows: hash, size, the first 40 lines and the total line count.

    Raises:
        ApiError: `404 path_not_found` or `422 adapter_invalid` (not a small `.py` file).
    """
    if not path.is_file():
        raise ApiError("path_not_found", f"'{path}' does not exist.", 404, {"path": str(path)})
    if path.suffix.lower() != ".py" or path.stat().st_size > MAX_ADAPTER_BYTES:
        raise ApiError(
            "adapter_invalid", "An adapter must be a small Python file (adapter.py).", 422, {"path": str(path)}
        )
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    return {
        "path": str(path),
        "sha256": file_sha256(path),
        "size_bytes": path.stat().st_size,
        "first_lines": lines[:PREVIEW_LINES],
        "total_lines": len(lines),
    }


def require_trust(path: Path, trust: dict[str, object] | None) -> str:
    """Check the user's confirmation and return the pinned hash.

    Raises:
        ApiError: `400 adapter_not_trusted` if the box was not ticked or the hash is not the file's current hash.
    """
    actual = file_sha256(path)
    if not trust or trust.get("confirmed") is not True:
        raise ApiError(
            "adapter_not_trusted", "Confirm that you trust this adapter code first.", 400, {"sha256": actual}
        )
    if str(trust.get("sha256", "")).lower() != actual:
        raise ApiError(
            "adapter_not_trusted",
            "The adapter changed after you confirmed it; review it again.",
            400,
            {"sha256": actual},
        )
    return actual
