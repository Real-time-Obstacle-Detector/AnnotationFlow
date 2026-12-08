"""The export stage end to end, and the outputs routes with re-export (OUT-01, OUT-06, OUT-07)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from pycocotools.coco import COCO

from app.core.config import Settings
from app.core.db import get_engine
from app.pipeline.runner import run_pipeline
from app.services.models.sources.roboflow.detector import RoboflowDetector
from app.worker.pipeline_worker import PipelineWorker
from tests.support import FakeClient, create_import, make_ctx, make_definition, make_images

ALL = {"formats": ["yolo", "coco", "voc"], "visualize": True, "zip": True}


def run_job(
    tmp_path: Path, export: dict[str, object], names: tuple[str, ...] = ("a.png", "b.png", "c.png", "d.png")
) -> Path:
    """Run validate, detect, split and export on small images and return the job folder."""
    ctx, _ = make_ctx(tmp_path, make_images(tmp_path / "in", list(names)))
    run_pipeline(make_definition(ratios=(0.5, 0.25, 0.25), export=export), ctx)
    return ctx.job_dir


def test_tree_has_every_format_stats_logs_and_visualized(tmp_path: Path) -> None:
    """All formats share one `images/` folder per split and the bundle has README, stats and logs."""
    job = run_job(tmp_path, ALL)
    dataset = job / "dataset"
    for split, count in (("train", 2), ("valid", 1), ("test", 1)):
        assert len(list((dataset / split / "images").glob("*.jpg"))) == count
        assert len(list((dataset / split / "labels").glob("*.txt"))) == count
        assert len(list((dataset / "annotations" / "voc" / split).glob("*.xml"))) == count
        assert (dataset / "annotations" / "coco" / f"instances_{split}.json").is_file()
        assert len(list((job / "visualized" / split).glob("*.jpg"))) == count
    assert yaml.safe_load((dataset / "data.yaml").read_text()) == {
        "path": ".", "train": "train/images", "val": "valid/images", "test": "test/images", "nc": 1, "names": ["bus"],
    }  # fmt: skip
    for name in ("README.md",):
        assert (dataset / name).is_file()
    for name in ("summary.json", "per_class.csv", "per_split.csv", "per_source.csv"):
        assert (dataset / "stats" / name).is_file()
    for name in ("job.txt", "job.jsonl", "export.txt", "validate.txt", "detect.txt"):
        assert (dataset / "logs" / name).is_file(), name
    assert "bus" in (job / "visualized" / "LEGEND.md").read_text()
    summary = json.loads((dataset / "stats" / "summary.json").read_text())
    assert summary["split"]["train"] == 2 and summary["totals"]["boxes"] == 4
    assert "validate" in summary["timings_s"]
    assert (dataset / "stats" / "per_class.csv").read_text().splitlines()[1].startswith("bus,")


def test_zip_contains_dataset_and_visualized_and_loads_in_pycocotools(tmp_path: Path) -> None:
    """The dataset ZIP is built at export time; a separate ZIP holds the drawn images."""
    job = run_job(tmp_path, ALL)
    dataset_zip = job / "export" / "job_test-dataset.zip"
    names = set(zipfile.ZipFile(dataset_zip).namelist())
    assert {"dataset/README.md", "dataset/data.yaml", "dataset/stats/summary.json", "visualized/LEGEND.md"} <= names
    assert any(n.startswith("dataset/train/images/") for n in names) and any(
        n.startswith("visualized/train/") for n in names
    )
    visualized = set(zipfile.ZipFile(job / "export" / "job_test-visualized.zip").namelist())
    assert "visualized/LEGEND.md" in visualized and not any(n.startswith("dataset/") for n in visualized)
    extracted = tmp_path / "x"
    zipfile.ZipFile(dataset_zip).extractall(extracted)
    api = COCO(str(extracted / "dataset" / "annotations" / "coco" / "instances_train.json"))
    assert len(api.getImgIds()) == 2 and len(api.getAnnIds()) == 2


def test_yolo_only_has_no_other_annotation_folders(tmp_path: Path) -> None:
    """Default config writes YOLO labels only and no visualized folder."""
    job = run_job(tmp_path, {})
    assert not (job / "dataset" / "annotations").exists() and not (job / "visualized").exists()
    assert (job / "dataset" / "data.yaml").exists() and (job / "export" / "job_test-dataset.zip").exists()


def test_coco_only_has_images_but_no_labels_folders(tmp_path: Path) -> None:
    """Without `yolo` the labels folders and data.yaml are not written; images are still shared."""
    job = run_job(tmp_path, {"formats": ["coco"], "zip": False})
    assert not (job / "dataset" / "data.yaml").exists() and not (job / "dataset" / "train" / "labels").exists()
    assert (job / "dataset" / "train" / "images").is_dir() and not (job / "export").exists()
    document = json.loads((job / "dataset" / "annotations" / "coco" / "instances_train.json").read_text())
    assert document["annotations"][0]["bbox"] == [40.0, 20.0, 20.0, 10.0] and document["categories"][0]["name"] == "bus"


def test_empty_images_are_listed_when_empty_labels_are_kept(tmp_path: Path) -> None:
    """With `include_empty` an image without boxes still gets a label file, a COCO image row and a VOC file."""
    from tests.support import make_definition as definition_with
    from tests.test_pipeline_runner import EMPTY

    ctx, _ = make_ctx(tmp_path, make_images(tmp_path / "in", ["e.png"]), client=FakeClient(EMPTY))
    run_pipeline(definition_with(detect={"include_empty": True}, export=ALL), ctx)
    dataset = ctx.job_dir / "dataset"
    assert (dataset / "train" / "labels" / "e.txt").read_text() == ""
    assert len(json.loads((dataset / "annotations" / "coco" / "instances_train.json").read_text())["images"]) == 1
    assert "<object>" not in (dataset / "annotations" / "voc" / "train" / "e.xml").read_text()


def test_invalid_formats_are_rejected(tmp_path: Path) -> None:
    """Unknown formats and an empty list fail config validation."""
    from pydantic import ValidationError

    from app.services.exports.stage import ExportConfig

    with pytest.raises(ValidationError):
        ExportConfig(formats=["xml"])  # type: ignore[list-item]
    with pytest.raises(ValidationError):
        ExportConfig(formats=[])
    assert ExportConfig(formats=["coco", "coco", "yolo"]).formats == ["coco", "yolo"]


@pytest.fixture
def finished_job(api: TestClient, settings: Settings) -> str:
    """A completed job with YOLO output only."""
    import_id = create_import(settings, ["a.png", "b.png", "c.png", "d.png"])
    stages = make_definition(ratios=(0.5, 0.25, 0.25)).model_dump(mode="json")["stages"]
    job_id = api.post("/api/v1/jobs", json={"source": {"import_id": import_id}, "stages": stages}).json()["job_id"]
    PipelineWorker(
        settings, worker_id="t", engine=get_engine(settings), detector_factory=lambda *_: RoboflowDetector(FakeClient())
    ).run_once()
    assert api.get(f"/api/v1/jobs/{job_id}").json()["status"] == "completed"
    return job_id


def test_outputs_and_downloads(api: TestClient, finished_job: str) -> None:
    """The dataset ZIP is ready, the drawn-box ZIP was not requested."""
    outputs = api.get(f"/api/v1/jobs/{finished_job}/outputs").json()
    assert outputs["dataset_zip"]["ready"] and outputs["dataset_zip"]["bytes"] > 0
    assert outputs["visualized_zip"] == {"ready": False, "requested": False, "bytes": None, "url": None}
    assert outputs["formats"] == ["yolo"] and outputs["export_state"] == "ready"
    download = api.get(outputs["dataset_zip"]["url"])
    assert download.status_code == 200 and download.headers["content-type"] == "application/zip"
    assert f"{finished_job}-dataset.zip" in download.headers["content-disposition"]
    missing = api.get(f"/api/v1/jobs/{finished_job}/outputs/visualized.zip")
    assert (missing.status_code, missing.json()["error"]["code"]) == (404, "output_not_requested")
    assert api.get("/api/v1/jobs/job_zz/outputs").json()["error"]["code"] == "job_not_found"


def test_re_export_writes_other_formats_without_detecting_again(
    api: TestClient, finished_job: str, settings: Settings
) -> None:
    """Re-export rewrites the dataset with COCO and drawn boxes from the stored detections."""
    response = api.post(f"/api/v1/jobs/{finished_job}/re-export", json={"formats": ["coco"], "visualize": True})
    assert response.status_code == 202
    outputs = api.get(f"/api/v1/jobs/{finished_job}/outputs").json()
    assert outputs["export_state"] == "ready" and outputs["formats"] == ["coco"]
    assert outputs["visualized_zip"]["ready"] and outputs["dataset_zip"]["ready"]
    job_dir = settings.jobs_dir / finished_job
    assert (job_dir / "dataset" / "annotations" / "coco" / "instances_train.json").is_file()
    assert not (job_dir / "dataset" / "data.yaml").exists()
    assert api.get(f"/api/v1/jobs/{finished_job}/outputs/visualized.zip").status_code == 200
    log = (job_dir / "logs" / "export.txt").read_text()
    assert "re-export started" in log


def test_re_export_needs_a_completed_job(api: TestClient, settings: Settings) -> None:
    """A queued job cannot be exported again."""
    import_id = create_import(settings, ["a.png"])
    stages = make_definition().model_dump(mode="json")["stages"]
    job_id = api.post("/api/v1/jobs", json={"source": {"import_id": import_id}, "stages": stages}).json()["job_id"]
    blocked = api.post(f"/api/v1/jobs/{job_id}/re-export", json={})
    assert (blocked.status_code, blocked.json()["error"]["code"]) == (409, "job_not_completed")
