"""WebP thumbnails (256 px) for the import file browser, cached under `<import>/thumbs/`."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

from app.shared import imageio  # noqa: F401  (registers the HEIC and AVIF decoders)

THUMB_SIZE = 256


def make_thumbnail(source: Path, target: Path, size: int = THUMB_SIZE) -> Path:
    """Write a WebP thumbnail whose longest side is `size` pixels and return its path.

    The cached file is reused when it is newer than the source.
    """
    if target.exists() and target.stat().st_mtime >= source.stat().st_mtime:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        thumb = (ImageOps.exif_transpose(image) or image).convert("RGB")
        thumb.thumbnail((size, size))
        thumb.save(target, format="WEBP", quality=80)
    return target


def image_dimensions(path: Path) -> tuple[int | None, int | None]:
    """Return `(width, height)` read from the file header, or `(None, None)` when unreadable."""
    try:
        with Image.open(path) as image:
            width, height = image.size
            return width, height
    except Exception:  # corrupt or unsupported files are still listed
        return None, None
