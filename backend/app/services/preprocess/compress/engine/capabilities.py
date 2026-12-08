"""Runtime probes of what this OpenCV build can encode.

AVIF needs a build with libavif (OpenCV 4.9 or newer) even though the `IMWRITE_AVIF_*`
constants always exist, so the only reliable test is to encode a tiny image. The JPEG
sampling-factor constants and the WebP lossless-mode constant are looked up by name.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

JPEG_SAMPLING_NAMES = ("444", "422", "420", "411", "440")


@lru_cache(maxsize=1)
def avif_available() -> bool:
    """Return whether `cv2.imencode('.avif', ...)` works in this build (cached; clear with `.cache_clear()`)."""
    try:
        ok, _buffer = cv2.imencode(".avif", np.zeros((8, 8, 3), np.uint8))
    except cv2.error:
        return False
    return bool(ok)


def jpeg_sampling_constants() -> dict[str, int]:
    """Return `{"420": cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420, ...}` for the constants this build has."""
    found: dict[str, int] = {}
    for name in JPEG_SAMPLING_NAMES:
        value = getattr(cv2, f"IMWRITE_JPEG_SAMPLING_FACTOR_{name}", None)
        if value is not None:
            found[name] = int(value)
    return found


def webp_lossless_mode_available() -> bool:
    """Return whether `IMWRITE_WEBP_LOSSLESS_MODE` exists (newer OpenCV only)."""
    return hasattr(cv2, "IMWRITE_WEBP_LOSSLESS_MODE")
