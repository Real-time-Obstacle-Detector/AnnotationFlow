"""Image validation, size probing and JPG normalization utilities (Pillow based)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

# Register HEIC/HEIF support once when the module is imported.
register_heif_opener()
try:  # AVIF decoding comes from pillow-heif when it was built with libavif.
    from pillow_heif import register_avif_opener

    register_avif_opener()
except ImportError:  # older pillow-heif builds register AVIF inside the HEIF opener
    pass

SUPPORTED_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
    ".heic",
    ".heif",
    ".avif",
}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz")


def is_supported_image(name: str) -> bool:
    """Return whether a file name has an image extension the pipeline accepts."""
    return Path(name).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def is_archive(name: str) -> bool:
    """Return whether a file name looks like a ZIP or TAR archive."""
    return name.lower().endswith(ARCHIVE_SUFFIXES)


class UnsupportedImageFormatError(ValueError):
    """Raised when an uploaded file extension is not supported."""


def validate_supported_image(path: Path) -> None:
    """Validate that a file has an image extension supported by the pipeline."""
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise UnsupportedImageFormatError(f"Unsupported image format: {path.suffix}")


def normalize_to_jpg(source_path: Path, destination_path: Path, quality: int = 95) -> Path:
    """Convert a supported image file to an RGB JPG.

    Args:
        source_path: Input image file path.
        destination_path: Output `.jpg` file path.
        quality: JPEG quality from 1 to 100.

    Returns:
        The destination path that was written.

    Raises:
        UnsupportedImageFormatError: If the source extension is not supported.
        ValueError: If quality is outside Pillow's accepted 1..100 range.
    """
    validate_supported_image(source_path)
    if not 1 <= quality <= 100:
        raise ValueError("quality must be between 1 and 100")

    destination_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(source_path) as image:
        # EXIF transpose keeps phone images upright before training/export.
        normalized = (ImageOps.exif_transpose(image) or image).convert("RGB")
        normalized.save(
            destination_path,
            format="JPEG",
            quality=quality,
            subsampling=0,
            optimize=False,
            progressive=False,
        )

    return destination_path


def image_size(path: Path) -> tuple[int, int]:
    """Return `(width, height)` of an image after EXIF orientation is applied."""
    with Image.open(path) as image:
        return (ImageOps.exif_transpose(image) or image).size
