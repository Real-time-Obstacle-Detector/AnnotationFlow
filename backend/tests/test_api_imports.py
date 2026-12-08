"""HTTP tests of the imports routes with the inline worker (IM-01, IM-07)."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import Settings, get_settings
from app.services.imports.engine import gdrive
from tests.support import make_images, make_video
from tests.test_import_gdrive import FakeDrive

BASE = "/api/v1/imports"


@pytest.fixture
def inline(settings: Settings) -> Iterator[TestClient]:
    """A client whose background imports run inline (after the response)."""
    from app.core.secrets import vault
    from app.main import app

    settings.inline_worker = True
    vault.clear()
    app.dependency_overrides[get_settings] = lambda: settings
    previous = gdrive.get_downloader()
    try:
        yield TestClient(app, headers={"X-AnnotationFlow": "1"})
    finally:
        app.dependency_overrides.clear()
        gdrive.set_downloader(previous)


def png(color: int = 1, size: tuple[int, int] = (40, 30)) -> bytes:
    """PNG bytes with a flat colour."""
    buffer = io.BytesIO()
    Image.new("RGB", size, (color, 50, 50)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_upload_appends_and_lists_skipped(inline: TestClient) -> None:
    """Unsupported files are skipped; a second call with `import_id` appends to the same import."""
    first = inline.post(
        f"{BASE}/upload",
        files=[("files", ("a.png", png(1), "image/png")), ("files", ("notes.txt", b"hi", "text/plain"))],
        data={"name": "street"},
    )
    assert first.status_code == 201
    body = first.json()
    assert body["files_added"] == 1 and body["skipped"] == [{"name": "notes.txt", "reason": "unsupported_type"}]
    more = inline.post(
        f"{BASE}/upload", files=[("files", ("b.png", png(2), "image/png"))], data={"import_id": body["import_id"]}
    )
    assert more.status_code == 201 and more.json()["import_id"] == body["import_id"]
    detail = inline.get(f"{BASE}/{body['import_id']}").json()
    assert (detail["file_count"], detail["status"], detail["name"]) == (2, "ready", "street")
    assert detail["report"]["skipped"] == {"unsupported_type": 1}


def test_upload_errors(inline: TestClient) -> None:
    """Only non-images, an unknown import and a closed import are errors."""
    none = inline.post(f"{BASE}/upload", files=[("files", ("n.txt", b"x", "text/plain"))])
    assert (none.status_code, none.json()["error"]["code"]) == (422, "no_images_found")
    unknown = inline.post(
        f"{BASE}/upload", files=[("files", ("a.png", png(), "image/png"))], data={"import_id": "imp_zz"}
    )
    assert (unknown.status_code, unknown.json()["error"]["code"]) == (404, "import_not_found")


def test_folder_reference_is_synchronous_and_copy_is_queued(
    inline: TestClient, settings: Settings, tmp_path: Path
) -> None:
    """Small reference imports answer 201; copy imports answer 202 and finish through the worker."""
    root = tmp_path / "street"
    make_images(root, ["a.png", "b.png"])
    quick = inline.post(f"{BASE}/folder", json={"path": str(root), "mode": "reference"})
    assert quick.status_code == 201 and quick.json()["status"] == "ready" and quick.json()["files_added"] == 2
    queued = inline.post(f"{BASE}/folder", json={"path": str(root), "mode": "copy", "name": "copy"})
    assert queued.status_code == 202
    detail = inline.get(f"{BASE}/{queued.json()['import_id']}").json()
    assert (detail["status"], detail["file_count"], detail["name"]) == ("ready", 2, "copy")
    assert detail["report"]["sources"] == {"folder": 2}


def test_folder_errors(inline: TestClient, tmp_path: Path) -> None:
    """Unknown path 404, system path 403, empty folder 422."""
    assert inline.post(f"{BASE}/folder", json={"path": str(tmp_path / "x")}).json()["error"]["code"] == "path_not_found"
    forbidden = inline.post(f"{BASE}/folder", json={"path": "/"})
    assert (forbidden.status_code, forbidden.json()["error"]["code"]) == (403, "path_not_allowed")
    (tmp_path / "empty").mkdir()
    empty = inline.post(f"{BASE}/folder", json={"path": str(tmp_path / "empty")})
    assert (empty.status_code, empty.json()["error"]["code"]) == (422, "no_images_found")


def zip_bytes(members: dict[str, bytes]) -> bytes:
    """A ZIP in memory."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def test_archive_upload_and_unsafe_archive(inline: TestClient) -> None:
    """A good ZIP is extracted by the worker; a traversal ZIP is refused with the reason."""
    good = inline.post(
        f"{BASE}/archive", files={"file": ("batch.zip", zip_bytes({"d/a.png": png(1), "b.png": png(2), "x.txt": b"1"}))}
    )
    assert good.status_code == 202
    detail = inline.get(f"{BASE}/{good.json()['import_id']}").json()
    assert (detail["status"], detail["file_count"]) == ("ready", 2)
    assert detail["report"]["skipped"] == {"unsupported_type": 1}

    bad = inline.post(f"{BASE}/archive", files={"file": ("bad.zip", zip_bytes({"../evil.png": png()}))})
    assert (bad.status_code, bad.json()["error"]["code"]) == (422, "archive_unsafe")
    assert bad.json()["error"]["details"]["reason"] == "path_traversal"
    wrong = inline.post(f"{BASE}/archive", files={"file": ("a.rar", b"x")})
    assert (wrong.status_code, wrong.json()["error"]["code"]) == (415, "archive_type_unsupported")


def test_archive_from_local_path(inline: TestClient, tmp_path: Path) -> None:
    """JSON `{path}` imports a local archive and keeps it in place."""
    archive = tmp_path / "local.zip"
    archive.write_bytes(zip_bytes({"a.png": png()}))
    response = inline.post(f"{BASE}/archive", json={"path": str(archive)})
    assert response.status_code == 202 and archive.exists()
    assert inline.get(f"{BASE}/{response.json()['import_id']}").json()["file_count"] == 1
    assert inline.post(f"{BASE}/archive", json={}).status_code == 422


def test_video_import_groups_frames(inline: TestClient, tmp_path: Path) -> None:
    """Frames of an uploaded video share one group id and the near-identical ones are dropped."""
    video = make_video(tmp_path / "walk.avi", [10, 10])
    with video.open("rb") as handle:
        response = inline.post(
            f"{BASE}/video", files={"file": ("walk.avi", handle)}, data={"every_n": "2", "dedupe_threshold": "3"}
        )
    assert response.status_code == 202
    assert response.json()["video"]["frames"] == 20
    import_id = response.json()["import_id"]
    detail = inline.get(f"{BASE}/{import_id}").json()
    assert (detail["status"], detail["file_count"]) == ("ready", 2)
    assert detail["report"]["groups"] == 1 and detail["report"]["skipped"] == {"near_duplicate": 8}
    files = inline.get(f"{BASE}/{import_id}/files").json()["items"]
    assert len({item["group_id"] for item in files}) == 1 and files[0]["group_id"].startswith("grp_")
    assert files[0]["name"].startswith("walk_f")


def test_video_unreadable(inline: TestClient) -> None:
    """A non-video upload is `415 video_unreadable`."""
    response = inline.post(f"{BASE}/video", files={"file": ("x.mp4", b"nope")})
    assert (response.status_code, response.json()["error"]["code"]) == (415, "video_unreadable")


def test_gdrive_route_with_mocked_download(inline: TestClient, tmp_path: Path) -> None:
    """The route validates the link, queues it and the mocked downloader supplies the images."""
    assert (
        inline.post(f"{BASE}/gdrive", json={"url": "https://example.com/x"}).json()["error"]["code"]
        == "gdrive_url_invalid"
    )
    make_images(tmp_path / "remote", ["a.png", "b.png"])
    gdrive.set_downloader(FakeDrive(tmp_path / "remote"))
    response = inline.post(f"{BASE}/gdrive", json={"url": "https://drive.google.com/drive/folders/1AbCdEfGhIjKlMn"})
    assert response.status_code == 202 and response.json()["drive_kind"] == "folder"
    assert inline.get(f"{BASE}/{response.json()['import_id']}").json()["file_count"] == 2

    gdrive.set_downloader(FakeDrive(error=gdrive.GdriveError("gdrive_not_public", "private")))
    failed = inline.post(f"{BASE}/gdrive", json={"url": "https://drive.google.com/file/d/1AbCdEfGhIjKlMn/view"})
    detail = inline.get(f"{BASE}/{failed.json()['import_id']}").json()
    assert detail["status"] == "failed" and detail["error"]["code"] == "gdrive_not_public"


def test_files_listing_thumbnail_and_delete(inline: TestClient) -> None:
    """Files are paged and filterable, thumbnails are WebP, and delete removes the import."""
    files = [("files", (f"img_{i}.png", png(i, (400, 200)), "image/png")) for i in range(5)]
    import_id = inline.post(f"{BASE}/upload", files=files).json()["import_id"]
    page = inline.get(f"{BASE}/{import_id}/files", params={"page_size": 2, "page": 2}).json()
    assert (page["total"], page["total_pages"], len(page["items"])) == (5, 3, 2)
    assert page["items"][0]["name"] == "img_2.png" and (page["items"][0]["width"], page["items"][0]["height"]) == (
        400,
        200,
    )
    assert [i["name"] for i in inline.get(f"{BASE}/{import_id}/files", params={"q": "IMG_4"}).json()["items"]] == [
        "img_4.png"
    ]
    thumb = inline.get(page["items"][0]["thumb_url"])
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/webp"
    assert max(Image.open(io.BytesIO(thumb.content)).size) == 256
    assert inline.get(f"{BASE}/{import_id}/files/f_nope/thumb").json()["error"]["code"] == "file_not_found"
    assert inline.get(BASE).json()["total"] == 1
    assert inline.delete(f"{BASE}/{import_id}").status_code == 204
    assert inline.get(f"{BASE}/{import_id}").status_code == 404


def test_delete_is_refused_while_a_job_uses_the_import(inline: TestClient, settings: Settings) -> None:
    """A queued job that names the import blocks deletion."""
    import_id = inline.post(f"{BASE}/upload", files=[("files", ("a.png", png(), "image/png"))]).json()["import_id"]
    job = inline.post(
        "/api/v1/jobs",
        json={
            "source": {"import_id": import_id},
            "stages": [{"name": n} for n in ("validate", "detect", "split", "export")],
        },
    )
    assert job.status_code == 202
    blocked = inline.delete(f"{BASE}/{import_id}")
    assert (blocked.status_code, blocked.json()["error"]["code"]) == (409, "import_in_use")


def test_job_waits_for_a_ready_import(inline: TestClient, tmp_path: Path) -> None:
    """Planning against an import that is still queued is `409 import_not_ready`."""
    from app.core.db import get_engine, session_scope
    from app.main import app
    from app.services.imports import repository
    from app.services.imports.models import ImportRecord

    configured = app.dependency_overrides[get_settings]()
    with session_scope(get_engine(configured)) as session:
        repository.insert_import(session, ImportRecord(id="imp_q", kind="folder", status="queued", dir=str(tmp_path)))
    plan = inline.post(
        "/api/v1/jobs/plan",
        json={
            "source": {"import_id": "imp_q"},
            "stages": [{"name": n} for n in ("validate", "detect", "split", "export")],
        },
    )
    assert (plan.status_code, plan.json()["error"]["code"]) == (409, "import_not_ready")


def test_events_stream_ends_with_the_import_status(inline: TestClient, tmp_path: Path) -> None:
    """SSE replays progress, per-image `#import` logs and the final status, then `end`."""
    root = tmp_path / "p"
    make_images(root, ["a.png", "b.png"])
    import_id = inline.post(f"{BASE}/folder", json={"path": str(root), "mode": "copy"}).json()["import_id"]
    with inline.stream("GET", f"{BASE}/{import_id}/events") as response:
        text = "".join(response.iter_text())
    assert "event: import_status" in text and "event: log" in text and text.rstrip().endswith("data: end")
    assert '"tag":"#import"' in text.replace(" ", "") and "a.png" in text
