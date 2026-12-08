"""Safe archive extraction: normal archives work, malicious ones are refused (IM-03)."""

from __future__ import annotations

import io
import tarfile
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from app.services.imports.engine.archive import ArchiveLimits, ArchiveUnsafe, extract_archive, inspect_archive

LIMITS = ArchiveLimits(max_files=100, max_bytes=10_000_000, max_ratio=100.0)


def png_bytes(color: int = 10) -> bytes:
    """A tiny valid PNG."""
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (color, 0, 0)).save(buffer, format="PNG")
    return buffer.getvalue()


def make_zip(path: Path, members: dict[str, bytes]) -> Path:
    """Write a ZIP with the given members."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


def make_tar(path: Path, members: dict[str, bytes], mode: str = "w:gz") -> Path:
    """Write a TAR (gzip by default)."""
    with tarfile.open(path, mode) as archive:  # type: ignore[call-overload]
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return path


def test_zip_extracts_images_and_skips_other_files(tmp_path: Path) -> None:
    """Images keep their relative path; notes and macOS junk are reported as skipped."""
    archive = make_zip(
        tmp_path / "a.zip",
        {"street/a.png": png_bytes(1), "b.png": png_bytes(2), "notes.txt": b"hi", "__MACOSX/._a.png": b"x"},
    )
    result = extract_archive(archive, tmp_path / "out", LIMITS)
    assert sorted(name for name, _ in result.files) == ["b.png", "street/a.png"]
    assert all(path.is_file() for _, path in result.files)
    assert dict(result.skipped) == {"notes.txt": "unsupported_type", "__MACOSX/._a.png": "hidden"}


@pytest.mark.parametrize("suffix,mode", [(".tar", "w"), (".tar.gz", "w:gz"), (".tgz", "w:gz")])
def test_tar_variants_extract(tmp_path: Path, suffix: str, mode: str) -> None:
    """`.tar`, `.tar.gz` and `.tgz` are supported."""
    archive = make_tar(tmp_path / f"a{suffix}", {"x/one.png": png_bytes()}, mode)
    result = extract_archive(archive, tmp_path / "out", LIMITS)
    assert [name for name, _ in result.files] == ["x/one.png"]


@pytest.mark.parametrize("name", ["../evil.png", "a/../../evil.png", "/abs/evil.png", "C:/evil.png", "..\\evil.png"])
def test_zip_path_traversal_is_refused(tmp_path: Path, name: str) -> None:
    """Parent segments, absolute paths and drive letters never leave the folder."""
    archive = make_zip(tmp_path / "bad.zip", {"ok.png": png_bytes(), name: png_bytes()})
    with pytest.raises(ArchiveUnsafe) as error:
        extract_archive(archive, tmp_path / "out", LIMITS)
    assert error.value.reason == "path_traversal"
    assert not (tmp_path / "evil.png").exists()


def test_tar_path_traversal_is_refused(tmp_path: Path) -> None:
    """The same rule holds for TAR members."""
    archive = make_tar(tmp_path / "bad.tar.gz", {"../evil.png": png_bytes()})
    with pytest.raises(ArchiveUnsafe) as error:
        inspect_archive(archive, LIMITS)
    assert error.value.reason == "path_traversal"


def test_zip_symlink_is_refused(tmp_path: Path) -> None:
    """A member whose Unix mode says symlink is refused."""
    path = tmp_path / "link.zip"
    with zipfile.ZipFile(path, "w") as archive:
        info = zipfile.ZipInfo("link.png")
        info.external_attr = (0o120777) << 16
        archive.writestr(info, "/etc/passwd")
    with pytest.raises(ArchiveUnsafe) as error:
        inspect_archive(path, LIMITS)
    assert error.value.reason == "symlink"


def test_tar_symlink_and_device_are_refused(tmp_path: Path) -> None:
    """Symbolic links, hard links and device files are refused."""
    for kind, expected in (
        (tarfile.SYMTYPE, "symlink"),
        (tarfile.LNKTYPE, "symlink"),
        (tarfile.CHRTYPE, "special_file"),
    ):
        path = tmp_path / f"{expected}-{kind.decode()}.tar"
        with tarfile.open(path, "w") as archive:
            info = tarfile.TarInfo("thing.png")
            info.type = kind
            info.linkname = "/etc/passwd"
            archive.addfile(info)
        with pytest.raises(ArchiveUnsafe) as error:
            inspect_archive(path, LIMITS)
        assert error.value.reason == expected


def test_too_many_files(tmp_path: Path) -> None:
    """More members than `max_files` is refused."""
    archive = make_zip(tmp_path / "many.zip", {f"{i}.png": png_bytes(i) for i in range(5)})
    with pytest.raises(ArchiveUnsafe) as error:
        inspect_archive(archive, ArchiveLimits(max_files=4))
    assert error.value.reason == "too_many_files"


def test_too_large(tmp_path: Path) -> None:
    """A total uncompressed size above `max_bytes` is refused."""
    archive = make_zip(tmp_path / "big.zip", {"a.png": b"x" * 5000})
    with pytest.raises(ArchiveUnsafe) as error:
        inspect_archive(archive, ArchiveLimits(max_bytes=1000, max_ratio=1e9))
    assert error.value.reason == "too_large"


def test_zip_bomb_ratio(tmp_path: Path) -> None:
    """A tiny archive that expands more than 100x is refused as a bomb."""
    archive = make_zip(tmp_path / "bomb.zip", {"a.png": b"\x00" * 5_000_000})
    assert archive.stat().st_size < 50_000
    with pytest.raises(ArchiveUnsafe) as error:
        inspect_archive(archive, ArchiveLimits(max_bytes=10**9, max_ratio=100))
    assert error.value.reason == "ratio_exceeded"


def test_lying_header_cannot_defeat_the_size_limit(tmp_path: Path) -> None:
    """Bytes are counted while streaming, so a member bigger than its header says is stopped."""
    archive = make_zip(tmp_path / "ok.zip", {"a.png": png_bytes()})
    data = bytearray(archive.read_bytes())
    # Patch the declared uncompressed size in the central directory to 1 byte.
    central = data.rfind(b"PK\x01\x02")
    data[central + 24 : central + 28] = (1).to_bytes(4, "little")
    archive.write_bytes(bytes(data))
    with pytest.raises((ArchiveUnsafe, zipfile.BadZipFile)):
        extract_archive(archive, tmp_path / "out", LIMITS)


def test_damaged_archive_is_unreadable(tmp_path: Path) -> None:
    """Garbage with a .zip name is reported as unreadable."""
    path = tmp_path / "broken.zip"
    path.write_bytes(b"not a zip")
    with pytest.raises(ArchiveUnsafe) as error:
        inspect_archive(path, LIMITS)
    assert error.value.reason == "unreadable"
