"""Local folder import: path safety checks, a recursive walk and copy / move / reference ingest.

Folders under system locations are refused. Symbolic links are skipped so a link
inside a photo folder cannot pull in files from elsewhere. See docs:
11-image-importing/README and 01-system-design/06-security-and-privacy section 3.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path, PureWindowsPath

from app.services.imports.service import Entry, Manifest, unique_name
from app.shared.imageio import SUPPORTED_IMAGE_EXTENSIONS

_POSIX_BLOCKED = (
    "/System",
    "/Library",
    "/usr",
    "/bin",
    "/sbin",
    "/etc",
    "/dev",
    "/proc",
    "/sys",
    "/boot",
    "/private/etc",
    "/private/var/db",
)
_WINDOWS_BLOCKED = ("C:\\Windows", "C:\\Program Files", "C:\\Program Files (x86)", "C:\\ProgramData")


class FolderNotAllowed(Exception):
    """The folder is a system location or the app's own data."""


class FolderNotFound(Exception):
    """The path does not exist or is not a folder."""


def resolve_folder(raw: str, protected: Iterable[Path] = ()) -> Path:
    """Resolve a user supplied folder path and refuse system folders.

    Args:
        raw: Path typed or picked by the user (`~` is expanded).
        protected: Extra folders to refuse, such as the app home.

    Returns:
        The real path of the folder.

    Raises:
        FolderNotFound: If it does not exist or is not a folder.
        FolderNotAllowed: If it is `/`, a drive root or inside a system folder.
    """
    path = Path(raw).expanduser()
    if not path.exists() or not path.is_dir():
        raise FolderNotFound(f"Folder '{raw}' was not found.")
    real = path.resolve()
    if real == Path(real.anchor):
        raise FolderNotAllowed("The root of a drive cannot be imported.")
    if PureWindowsPath(str(real)).drive:  # a Windows path such as C:\\Users\\me
        lowered = str(real).lower()
        if any(
            lowered == blocked.lower() or lowered.startswith(blocked.lower() + "\\") for blocked in _WINDOWS_BLOCKED
        ):
            raise FolderNotAllowed("System folders cannot be imported.")
    else:
        text = real.as_posix()
        if any(text == blocked or text.startswith(blocked + "/") for blocked in _POSIX_BLOCKED):
            raise FolderNotAllowed("System folders cannot be imported.")
    for blocked_path in protected:
        resolved = blocked_path.resolve()
        if real == resolved or real.is_relative_to(resolved):
            raise FolderNotAllowed("The AnnotationFlow data folder cannot be imported.")
    return real


def normalize_extensions(extensions: list[str] | None) -> set[str]:
    """Return the lowercase extension set (with dots) to accept; `None` means every image type."""
    if not extensions:
        return set(SUPPORTED_IMAGE_EXTENSIONS)
    return {"." + item.lower().lstrip(".") for item in extensions}


def walk_folder(root: Path, recursive: bool, extensions: set[str]) -> Iterator[tuple[Path, str | None]]:
    """Yield `(file, skip_reason)` for every file under `root` in a stable order.

    `skip_reason` is `None` for files to import, otherwise `symlink`, `hidden` or
    `unsupported_type`. Symlinked folders are not entered.
    """
    for current, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(name for name in dirs if not Path(current, name).is_symlink())
        if not recursive:
            dirs[:] = []
        for name in sorted(files):
            path = Path(current) / name
            if path.is_symlink():
                yield path, "symlink"
            elif name.startswith("."):
                yield path, "hidden"
            elif path.suffix.lower() not in extensions:
                yield path, "unsupported_type"
            else:
                yield path, None


def has_images(root: Path, recursive: bool, extensions: set[str]) -> bool:
    """Return whether the folder holds at least one importable image (stops at the first)."""
    return any(reason is None for _path, reason in walk_folder(root, recursive, extensions))


def count_images(root: Path, recursive: bool, extensions: set[str], limit: int) -> int:
    """Count importable images, stopping once `limit` is passed."""
    count = 0
    for _path, reason in walk_folder(root, recursive, extensions):
        if reason is None:
            count += 1
            if count > limit:
                break
    return count


def ingest(
    import_dir: Path,
    manifest: Manifest,
    candidates: Iterable[tuple[Path, str | None]],
    mode: str,
    source: str,
    group_id: str | None = None,
    on_file: Callable[[Path, int], None] | None = None,
) -> list[Path]:
    """Add files to an import by copying, moving or referencing them.

    Args:
        import_dir: The import's folder.
        manifest: Manifest to extend (the caller saves it).
        candidates: `(file, skip_reason)` pairs; skipped ones are only counted.
        mode: `copy`, `move` or `reference`.
        source: Source label stored on each entry.
        group_id: Group shared by every file added by this call.
        on_file: Called with `(path, bytes)` after each file is added.

    Returns:
        The paths of the files that were added (as stored).
    """
    files_dir = import_dir / "files"
    if mode != "reference":
        files_dir.mkdir(parents=True, exist_ok=True)
    taken = manifest.names()
    added: list[Path] = []
    for path, reason in candidates:
        if reason is not None:
            manifest.add_skipped(path.name, reason)
            continue
        name = unique_name(path.name, taken)
        taken.add(name)
        size = path.stat().st_size
        if mode == "reference":
            manifest.entries.append(Entry(name=name, path=str(path), ref=True, group_id=group_id, source=source))
            added.append(path)
        else:
            target = files_dir / name
            (shutil.move if mode == "move" else shutil.copy2)(path, target)
            manifest.entries.append(Entry(name=name, path=name, group_id=group_id, source=source))
            added.append(target)
        if on_file:
            on_file(path, size)
    return added
