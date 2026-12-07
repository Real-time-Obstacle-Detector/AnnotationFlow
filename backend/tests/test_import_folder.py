"""Local folder import: path rules, walking and ingest modes (IM-02)."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.services.imports import service
from app.services.imports.engine import folder
from app.services.imports.service import Manifest
from tests.support import make_images


def test_walk_filters_by_extension_and_skips_hidden_and_symlinks(tmp_path: Path) -> None:
    """Only images are imported; hidden files, symlinks and other types are reported."""
    root = tmp_path / "photos"
    make_images(root, ["a.png", "b.JPG", "caf\u00e9 \u5199\u771f.png"])
    make_images(root / "sub", ["c.webp"])
    (root / "notes.txt").write_text("x")
    (root / ".hidden.png").write_bytes(b"x")
    (root / "link.png").symlink_to(root / "a.png")
    found = {path.name: reason for path, reason in folder.walk_folder(root, True, folder.normalize_extensions(None))}
    assert found["a.png"] is None and found["b.JPG"] is None and found["c.webp"] is None
    assert found["caf\u00e9 \u5199\u771f.png"] is None
    assert found["notes.txt"] == "unsupported_type"
    assert found[".hidden.png"] == "hidden"
    assert found["link.png"] == "symlink"


def test_non_recursive_and_custom_extensions(tmp_path: Path) -> None:
    """`recursive=False` stays in the top folder and `extensions` narrows the set."""
    root = tmp_path / "p"
    make_images(root, ["a.png", "b.jpg"])
    make_images(root / "deep", ["c.png"])
    flat = [p.name for p, r in folder.walk_folder(root, False, folder.normalize_extensions(["png"])) if r is None]
    assert flat == ["a.png"]


@pytest.mark.parametrize("blocked", ["/", "/System", "/usr/lib", "/etc"])
def test_system_folders_are_refused(blocked: str) -> None:
    """The root and system locations cannot be imported."""
    if not Path(blocked).exists():
        pytest.skip("not on this OS")
    with pytest.raises(folder.FolderNotAllowed):
        folder.resolve_folder(blocked)


def test_missing_folder_and_app_home(tmp_path: Path) -> None:
    """Unknown paths are not found and the app's own data folder is protected."""
    with pytest.raises(folder.FolderNotFound):
        folder.resolve_folder(str(tmp_path / "nope"))
    home = tmp_path / "home"
    (home / "imports").mkdir(parents=True)
    with pytest.raises(folder.FolderNotAllowed):
        folder.resolve_folder(str(home / "imports"), protected=[home])


@pytest.mark.parametrize("mode", ["copy", "reference", "move"])
def test_ingest_modes(tmp_path: Path, mode: str) -> None:
    """Copy and move put files under `files/`; reference keeps the original path. Clashes get a suffix."""
    src = tmp_path / "src"
    make_images(src, ["a.png"])
    make_images(src / "x", ["a.png"])
    import_dir = tmp_path / "imp"
    manifest = Manifest()
    candidates = [(p, None) for p, _ in folder.walk_folder(src, True, folder.normalize_extensions(None))]
    folder.ingest(import_dir, manifest, candidates, mode, "folder")
    service.save_manifest(import_dir, manifest)
    assert [e.name for e in manifest.entries] == ["a.png", "a_2.png"]
    files = service.list_import_files(import_dir)
    assert len(files) == 2
    if mode == "reference":
        assert all(f.is_relative_to(src) for f in files) and not (import_dir / "files").exists()
    else:
        assert all(f.is_relative_to(import_dir / "files") for f in files)
    assert (src / "a.png").exists() == (mode != "move")


def test_report_counts_duplicates_and_sources(tmp_path: Path) -> None:
    """The report counts bytes, exact duplicates by sha256 and sources."""
    import_dir = tmp_path / "imp"
    (import_dir / "files").mkdir(parents=True)
    (import_dir / "files" / "a.png").write_bytes(b"same")
    (import_dir / "files" / "b.png").write_bytes(b"same")
    (import_dir / "files" / "c.png").write_bytes(b"other")
    manifest = Manifest(
        entries=[
            service.Entry("a.png", "a.png", source="folder"),
            service.Entry("b.png", "b.png", source="folder"),
            service.Entry("c.png", "c.png", source="archive:x.zip"),
        ]
    )
    manifest.add_skipped("n.txt", "unsupported_type")
    service.save_manifest(import_dir, manifest)
    report = service.build_report(import_dir)
    assert (report["files"], report["bytes"], report["duplicates_in_import"]) == (3, 13, 1)
    assert report["sources"] == {"folder": 2, "archive": 1}
    assert report["skipped"] == {"unsupported_type": 1}
