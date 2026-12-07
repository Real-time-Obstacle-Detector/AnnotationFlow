"""Safe extraction of ZIP and TAR archives (docs: 01-system-design/06-security-and-privacy section 3).

Every member is checked before anything is written: absolute paths, `..` segments,
symlinks, hard links and device files are refused, and the member count, the total
uncompressed size and the compression ratio stay within the configured limits.
Extraction then streams each image member to a path that is verified to stay
inside the destination, counting the bytes actually written so a lying header
cannot defeat the size limit.
"""

from __future__ import annotations

import re
import shutil
import tarfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from app.shared.imageio import is_supported_image

CHUNK = 1024 * 1024
_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")
_ZIP_SYMLINK_MODE = 0o120000
_ZIP_TYPE_MASK = 0o170000


class ArchiveUnsafe(Exception):
    """The archive breaks a safety rule.

    Attributes:
        reason: `path_traversal`, `too_many_files`, `too_large`, `ratio_exceeded`,
            `symlink`, `special_file` or `unreadable`.
        detail: Human sentence with the offending member or limit.
    """

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class ArchiveLimits:
    """Upper bounds for one archive (all configurable through settings)."""

    max_files: int = 200_000
    max_bytes: int = 50 * 1024**3
    max_ratio: float = 100.0


@dataclass
class Member:
    """One regular file inside an archive."""

    name: str
    size: int


@dataclass
class ExtractResult:
    """What an extraction produced."""

    files: list[tuple[str, Path]] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)


def archive_kind(path: Path) -> str | None:
    """Return `zip`, `tar` or `None` for the archive type of a file name."""
    name = path.name.lower()
    if name.endswith(".zip"):
        return "zip"
    if name.endswith((".tar", ".tar.gz", ".tgz")):
        return "tar"
    return None


def clean_member_name(raw: str) -> str:
    """Return a safe relative POSIX path for a member name.

    Raises:
        ArchiveUnsafe: `path_traversal` for absolute names, drive letters, NUL bytes or `..` segments.
    """
    name = raw.replace("\\", "/")
    if "\x00" in name or name.startswith("/") or _DRIVE_PREFIX.match(name):
        raise ArchiveUnsafe("path_traversal", f"Member '{raw}' has an absolute path.")
    parts = [part for part in PurePosixPath(name).parts if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise ArchiveUnsafe("path_traversal", f"Member '{raw}' leaves the extraction folder.")
    return "/".join(parts)


def is_junk(name: str) -> bool:
    """Return whether a member is OS metadata (`__MACOSX/`, `._x.jpg`, `.DS_Store`, hidden files)."""
    parts = name.split("/")
    return "__MACOSX" in parts or any(part.startswith(".") for part in parts)


def _check_totals(members: list[Member], archive_bytes: int, limits: ArchiveLimits) -> None:
    """Apply the member-count, total-size and ratio limits."""
    if len(members) > limits.max_files:
        raise ArchiveUnsafe("too_many_files", f"The archive has more than {limits.max_files} files.")
    total = sum(member.size for member in members)
    if total > limits.max_bytes:
        raise ArchiveUnsafe("too_large", f"The archive expands to more than {limits.max_bytes} bytes.")
    if total > 0 and total / max(archive_bytes, 1) > limits.max_ratio:
        raise ArchiveUnsafe(
            "ratio_exceeded", f"The archive expands by more than {limits.max_ratio:g}x, which looks like a zip bomb."
        )


def inspect_zip(archive: Path, limits: ArchiveLimits) -> list[Member]:
    """Validate a ZIP's central directory and return its regular files."""
    try:
        with zipfile.ZipFile(archive) as handle:
            members: list[Member] = []
            for info in handle.infolist():
                name = clean_member_name(info.filename)
                mode = info.external_attr >> 16
                if mode & _ZIP_TYPE_MASK == _ZIP_SYMLINK_MODE:
                    raise ArchiveUnsafe("symlink", f"Member '{info.filename}' is a symbolic link.")
                if info.is_dir() or not name:
                    continue
                members.append(Member(name=name, size=info.file_size))
    except zipfile.BadZipFile as error:
        raise ArchiveUnsafe("unreadable", "The ZIP file is damaged or not a ZIP archive.") from error
    _check_totals(members, archive.stat().st_size, limits)
    return members


def inspect_tar(archive: Path, limits: ArchiveLimits) -> list[Member]:
    """Validate a TAR's members and return its regular files."""
    try:
        with tarfile.open(archive) as handle:
            members: list[Member] = []
            for info in handle:
                name = clean_member_name(info.name)
                if info.issym() or info.islnk():
                    raise ArchiveUnsafe("symlink", f"Member '{info.name}' is a link.")
                if info.isdir() or not name:
                    continue
                if not info.isreg():
                    raise ArchiveUnsafe("special_file", f"Member '{info.name}' is not a regular file.")
                members.append(Member(name=name, size=info.size))
    except (tarfile.TarError, EOFError) as error:
        raise ArchiveUnsafe("unreadable", "The TAR file is damaged or not a TAR archive.") from error
    _check_totals(members, archive.stat().st_size, limits)
    return members


def inspect_archive(archive: Path, limits: ArchiveLimits) -> list[Member]:
    """Validate any supported archive without extracting it.

    Raises:
        ArchiveUnsafe: For any broken safety rule.
        ValueError: If the file type is not ZIP or TAR.
    """
    kind = archive_kind(archive)
    if kind == "zip":
        return inspect_zip(archive, limits)
    if kind == "tar":
        return inspect_tar(archive, limits)
    raise ValueError(f"Unsupported archive type: {archive.name}")


def _target(dest: Path, name: str) -> Path:
    """Return the destination path of a member, verified to stay inside `dest`."""
    target = (dest / name).resolve()
    if not target.is_relative_to(dest.resolve()):
        raise ArchiveUnsafe("path_traversal", f"Member '{name}' leaves the extraction folder.")
    return target


def _copy_limited(source: object, target: Path, budget: int) -> int:
    """Stream `source` into `target`, failing when more than `budget` bytes arrive."""
    written = 0
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as out:
        while chunk := source.read(CHUNK):  # type: ignore[attr-defined]
            written += len(chunk)
            if written > budget:
                raise ArchiveUnsafe("too_large", f"Member '{target.name}' is larger than its header says.")
            out.write(chunk)
    return written


def extract_archive(
    archive: Path,
    dest: Path,
    limits: ArchiveLimits,
    only_images: bool = True,
    on_member: Callable[[int, int], None] | None = None,
) -> ExtractResult:
    """Extract a ZIP or TAR into `dest` after validating it.

    Args:
        archive: Archive file.
        dest: Empty or new folder; members keep their relative paths.
        limits: Safety limits.
        only_images: Write image files only; other members are reported as skipped.
        on_member: Called with `(done, total)` after each member is handled.

    Returns:
        The extracted `(relative_name, path)` pairs and the skipped `(name, reason)` pairs.

    Raises:
        ArchiveUnsafe: If a safety rule is broken (nothing is left half-trusted: callers delete `dest`).
    """
    members = inspect_archive(archive, limits)
    dest.mkdir(parents=True, exist_ok=True)
    result = ExtractResult()
    declared = {member.name: member.size for member in members}
    written_total = 0
    kind = archive_kind(archive)

    def handle(name: str, opener: Callable[[], object]) -> None:
        nonlocal written_total
        if is_junk(name):
            result.skipped.append((name, "hidden"))
        elif only_images and not is_supported_image(name):
            result.skipped.append((name, "unsupported_type"))
        else:
            target = _target(dest, name)
            stream = opener()
            try:
                written_total += _copy_limited(stream, target, max(declared.get(name, 0), 0) + CHUNK)
            finally:
                stream.close()  # type: ignore[attr-defined]
            if written_total > limits.max_bytes:
                raise ArchiveUnsafe("too_large", "The extracted data exceeds the size limit.")
            result.files.append((name, target))

    total = len(members)
    done = 0
    if kind == "zip":
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                name = clean_member_name(info.filename)
                if info.is_dir() or not name:
                    continue
                handle(name, lambda info=info: zf.open(info))  # type: ignore[misc]
                done += 1
                if on_member:
                    on_member(done, total)
    else:
        with tarfile.open(archive) as tf:
            for tinfo in tf:
                name = clean_member_name(tinfo.name)
                if tinfo.isdir() or not name:
                    continue
                extracted = tf.extractfile(tinfo)
                if extracted is None:
                    continue
                handle(name, lambda extracted=extracted: extracted)  # type: ignore[misc]
                done += 1
                if on_member:
                    on_member(done, total)
    return result


def remove_tree(path: Path) -> None:
    """Delete a folder tree, ignoring errors (cleanup after a refused archive)."""
    shutil.rmtree(path, ignore_errors=True)
