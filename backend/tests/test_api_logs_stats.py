"""Log search, tags, files and the stats route (LG-04, LG-05)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.db import get_engine
from app.shared.types import Detection, DetectorInfo, DetectParams
from app.worker.pipeline_worker import PipelineWorker
from tests.support import create_import, make_definition


class SelectiveDetector:
    """Finds a person in every image except those named `blank*`; raises for `broken*`."""

    def info(self) -> DetectorInfo:
        return DetectorInfo(name="fake", source="test")

    def predict(self, image_path: Path, params: DetectParams) -> list[Detection]:
        if image_path.name.startswith("broken"):
            raise RuntimeError("model exploded")
        if image_path.name.startswith("blank"):
            return []
        return [Detection(class_name="Person", class_id=0, score=0.9, x1=10, y1=10, x2=50, y2=40)]

    def close(self) -> None:
        return None


@pytest.fixture
def job(api: TestClient, settings: Settings) -> str:
    """A completed job with a duplicate, an unreadable file, a failed detection and an image with no detections."""
    names = ["a.png", "b.png", "blank1.png", "broken1.png", "c.png", "d.png"]
    import_id = create_import(settings, names)
    src = settings.imports_dir / import_id / "files"
    (src / "c.png").write_bytes((src / "a.png").read_bytes())  # exact duplicate of a.png
    (src / "d.png").write_bytes(b"not an image")  # unreadable
    stages = make_definition(ratios=(0.5, 0.25, 0.25)).model_dump(mode="json")["stages"]
    job_id = api.post("/api/v1/jobs", json={"source": {"import_id": import_id}, "stages": stages}).json()["job_id"]
    PipelineWorker(
        settings, worker_id="t", engine=get_engine(settings), detector_factory=lambda *_: SelectiveDetector()
    ).run_once()
    assert api.get(f"/api/v1/jobs/{job_id}").json()["status"] == "completed"
    return job_id


def test_stats_cards_and_pie(api: TestClient, job: str) -> None:
    """Duplicated, failed and skipped cards carry reasons; the pie counts splits and not annotated."""
    stats = api.get(f"/api/v1/jobs/{job}/stats").json()
    assert stats["partial"] is False and stats["status"] == "completed"
    assert stats["cards"] == {
        "duplicated": 1,
        "failed": 2,
        "skipped": 1,
        "skipped_reasons": {"no_detections": 1},
        "failed_reasons": {"predict_failed": 1, "unreadable": 1},
    }
    split = stats["split"]
    assert split["not_annotated"] == 2 and split["pending"] == 0
    assert split["train"] + split["valid"] + split["test"] == 2
    assert stats["classes"][0]["name"] == "Person" and stats["classes"][0]["images"] == 2
    assert sum(stats["classes"][0]["boxes"].values()) == 2
    assert stats["sources"] == {"original": 2} and stats["totals"]["items"] == 6
    assert {"validate", "detect", "split", "export"} <= set(stats["timings_s"])
    assert api.get("/api/v1/jobs/job_zz/stats").json()["error"]["code"] == "job_not_found"


def test_stats_are_partial_while_the_job_is_queued(api: TestClient, settings: Settings) -> None:
    """A job that has not started has empty but valid stats marked partial."""
    import_id = create_import(settings, ["a.png"])
    stages = make_definition().model_dump(mode="json")["stages"]
    job_id = api.post("/api/v1/jobs", json={"source": {"import_id": import_id}, "stages": stages}).json()["job_id"]
    stats = api.get(f"/api/v1/jobs/{job_id}/stats").json()
    assert stats["partial"] is True and stats["totals"]["items"] == 0


def test_stats_fall_back_to_job_items_rows(api: TestClient, settings: Settings, job: str) -> None:
    """Without `items.jsonl` the mirrored `job_items` rows give the same split and cards."""
    (settings.jobs_dir / job / "items.jsonl").unlink()
    stats = api.get(f"/api/v1/jobs/{job}/stats").json()
    assert stats["cards"]["duplicated"] == 1 and stats["split"]["not_annotated"] == 2
    assert stats["split"]["train"] + stats["split"]["valid"] + stats["split"]["test"] == 2


def test_log_search_filters(api: TestClient, job: str) -> None:
    """Tag, level, text, image and stage filters combine."""
    base = f"/api/v1/jobs/{job}/logs"
    everything = api.get(base, params={"page_size": 500}).json()
    assert everything["total"] >= 20 and all(r["job_id"] == job for r in everything["items"])
    detect = api.get(base, params={"tag": "#detect", "page_size": 500}).json()
    assert detect["total"] > 0 and {r["tag"] for r in detect["items"]} == {"#detect"}
    both = api.get(base, params=[("tag", "#detect"), ("tag", "validate"), ("page_size", 500)]).json()
    assert {r["tag"] for r in both["items"]} == {"#detect", "#validate"}
    errors = api.get(base, params={"level": "error", "page_size": 500}).json()
    assert {r["level"] for r in errors["items"]} == {"error"} and errors["total"] >= 2
    warnings = api.get(base, params={"level": "warning", "page_size": 500}).json()
    assert {r["level"] for r in warnings["items"]} == {"warning", "error"}
    words = api.get(base, params={"q": "PREDICT broken1", "page_size": 500}).json()
    assert [r["image"] for r in words["items"]] == ["broken1.jpg"] or all(
        "broken1" in (r["image"] or "") for r in words["items"]
    )
    assert words["total"] >= 1
    by_image = api.get(base, params={"image": "BLANK", "tag": "#detect", "level": "warning"}).json()
    assert by_image["total"] == 1 and by_image["items"][0]["message"].startswith("skipped, no detections")
    stage = api.get(base, params={"stage": "split", "page_size": 500}).json()
    assert stage["total"] > 0 and {r["stage"] for r in stage["items"]} == {"split"}
    combined = api.get(base, params={"tag": "#detect", "level": "error", "q": "exploded"}).json()
    assert combined["total"] == 1


def test_log_paging_and_order(api: TestClient, job: str) -> None:
    """Pages do not overlap and `order=desc` reverses the sequence."""
    base = f"/api/v1/jobs/{job}/logs"
    first = api.get(base, params={"page_size": 5}).json()
    second = api.get(base, params={"page_size": 5, "page": 2}).json()
    assert first["total_pages"] == -(-first["total"] // 5)
    assert not {r["seq"] for r in first["items"]} & {r["seq"] for r in second["items"]}
    newest = api.get(base, params={"page_size": 3, "order": "desc"}).json()["items"]
    oldest = api.get(base, params={"page_size": 500, "order": "asc"}).json()["items"]
    assert [r["seq"] for r in newest] == [r["seq"] for r in reversed(oldest)][:3]
    assert api.get(base, params={"page_size": 501}).status_code == 422
    assert api.get(base, params={"level": "loud"}).status_code == 422


def test_tags_endpoint_counts_lines_warnings_and_errors(api: TestClient, job: str) -> None:
    """Chips show how many lines, warnings and errors each tag has."""
    tags = {t["tag"]: t for t in api.get(f"/api/v1/jobs/{job}/logs/tags").json()["tags"]}
    assert {"#job", "#import", "#validate", "#detect", "#split", "#export"} <= set(tags)
    assert tags["#detect"]["errors"] == 1 and tags["#detect"]["warnings"] == 1
    assert tags["#validate"]["warnings"] == 1 and tags["#validate"]["errors"] == 1


def test_files_listing_download_and_archive(api: TestClient, settings: Settings, job: str) -> None:
    """Per-stage TXT files download as text, names are validated and the ZIP holds the logs folder."""
    listing = api.get(f"/api/v1/jobs/{job}/logs/files").json()["files"]
    names = {f["name"] for f in listing}
    assert {"job.txt", "detect.txt", "validate.txt", "export.txt"} <= names
    download = api.get(next(f["url"] for f in listing if f["name"] == "detect.txt"))
    assert download.status_code == 200 and download.headers["content-type"].startswith("text/plain")
    assert "#detect" in download.text and "blank1.jpg" in download.text
    assert f"{job}-detect.txt" in download.headers["content-disposition"]
    assert api.get(f"/api/v1/jobs/{job}/logs/files/nope.txt").json()["error"]["code"] == "log_file_not_found"
    assert api.get(f"/api/v1/jobs/{job}/logs/files/..%2Fjob.txt").status_code == 404
    archive = api.get(f"/api/v1/jobs/{job}/logs/archive")
    assert archive.status_code == 200
    members = zipfile.ZipFile(io.BytesIO(archive.content)).namelist()
    assert "logs/job.jsonl" in members and "logs/detect.txt" in members


def test_unknown_job_is_404_for_every_log_route(api: TestClient) -> None:
    """All log routes answer `job_not_found` for an unknown id."""
    for suffix in ("logs", "logs/tags", "logs/files", "logs/files/job.txt", "logs/archive"):
        response = api.get(f"/api/v1/jobs/job_zz/{suffix}")
        assert (response.status_code, response.json()["error"]["code"]) == (404, "job_not_found"), suffix


def test_search_skips_a_half_written_last_line(api: TestClient, settings: Settings, job: str) -> None:
    """A truncated JSON line (job still writing) is ignored instead of failing the request."""
    path = settings.jobs_dir / job / "logs" / "job.jsonl"
    before = api.get(f"/api/v1/jobs/{job}/logs", params={"page_size": 1}).json()["total"]
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"ts": "2026-01-01T00:00:00.000Z", "seq": 999999, "job_id"')
    assert api.get(f"/api/v1/jobs/{job}/logs", params={"page_size": 1}).json()["total"] == before
    assert json.loads(path.read_text().splitlines()[0])["job_id"] == job
