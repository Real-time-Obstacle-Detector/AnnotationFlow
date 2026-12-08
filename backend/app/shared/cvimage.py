"""OpenCV image helpers shared by the pre-processing services.

Loading falls back to Pillow for formats OpenCV cannot read (HEIC, some AVIF), always
returning an upright 8-bit BGR array. Writing goes through `cv2.imencode` so callers
can measure the real encoded size before touching the disk.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from app.shared import imageio  # noqa: F401  (registers the HEIF/AVIF Pillow openers)

JPEG_ARCHIVE_QUALITY = 95
PREVIEW_PROCESS_MAX_SIDE = 1600
PREVIEW_DISPLAY_MAX_SIDE = 1024


class ImageReadError(ValueError):
    """The file could not be decoded as an image."""


def load_bgr(path: Path) -> np.ndarray:
    """Read an image file as an upright BGR `uint8` array.

    Raises:
        ImageReadError: If neither OpenCV nor Pillow can decode the file.
    """
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is not None:
        return image
    try:
        with Image.open(path) as handle:
            rgb = np.asarray((ImageOps.exif_transpose(handle) or handle).convert("RGB"))
    except Exception as error:  # Pillow raises many types for corrupt files
        raise ImageReadError(f"could not decode image: {error}") from error
    return np.ascontiguousarray(rgb[..., ::-1])


def fit_max_side(image: np.ndarray, max_side: int) -> np.ndarray:
    """Return the image downscaled (INTER_AREA) so its longest side is at most `max_side`; never upscales."""
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return image
    ratio = max_side / longest
    return cv2.resize(
        image, (max(1, round(width * ratio)), max(1, round(height * ratio))), interpolation=cv2.INTER_AREA
    )


def encode(image: np.ndarray, ext: str, params: list[int] | None = None) -> bytes:
    """Encode an image to bytes with `cv2.imencode`.

    Raises:
        ValueError: If OpenCV cannot encode the format (for example AVIF without libavif).
    """
    try:
        ok, buffer = cv2.imencode(ext, image, params or [])
    except cv2.error as error:
        raise ValueError(f"cannot encode {ext}: {error}") from error
    if not ok:
        raise ValueError(f"cannot encode {ext}")
    return bytes(buffer.tobytes())


def decode(data: bytes) -> np.ndarray:
    """Decode encoded image bytes to BGR.

    Raises:
        ImageReadError: If the bytes are not a readable image.
    """
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ImageReadError("could not decode the encoded image")
    return image


def write_bytes(path: Path, data: bytes) -> None:
    """Write bytes to `path`, creating the folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def write_jpeg(path: Path, image: np.ndarray, quality: int = JPEG_ARCHIVE_QUALITY) -> int:
    """Write a JPEG and return its size in bytes."""
    data = encode(image, ".jpg", [cv2.IMWRITE_JPEG_QUALITY, quality])
    write_bytes(path, data)
    return len(data)


def gamma_lut(gamma: float) -> np.ndarray:
    """Return the 256-entry table for `out = 255 * (in / 255) ** (1 / gamma)`."""
    table = ((np.arange(256) / 255.0) ** (1.0 / gamma)) * 255.0
    return np.clip(np.rint(table), 0, 255).astype(np.uint8)


def apply_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    """Apply a gamma curve with `cv2.LUT` (gamma above 1 brightens shadows)."""
    return cv2.LUT(image, gamma_lut(gamma))


def encode_like(image: np.ndarray, suffix: str) -> tuple[bytes, str]:
    """Encode an image in the format of `suffix` at archive quality; unknown suffixes become JPEG.

    Returns:
        `(bytes, suffix_used)`.
    """
    suffix = suffix.lower()
    if suffix == ".png":
        return encode(image, ".png"), ".png"
    if suffix == ".webp":
        return encode(image, ".webp", [cv2.IMWRITE_WEBP_QUALITY, JPEG_ARCHIVE_QUALITY]), ".webp"
    return encode(image, ".jpg", [cv2.IMWRITE_JPEG_QUALITY, JPEG_ARCHIVE_QUALITY]), ".jpg"
