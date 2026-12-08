"""Privacy models, routes (PV-01, PV-07) and stage (PV-05) with injected detectors and a mocked download."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.pipeline.definition import StageSpec
from app.pipeline.errors import StageFailure
from app.pipeline.runner import run_pipeline
from app.pipeline.stage import PlanContext
from app.services.preprocess.privacy.engine import models, runtime
from app.services.preprocess.privacy.engine.face_yunet import FaceParams
from app.services.preprocess.privacy.engine.plate_lpd import PlateParams
from app.services.preprocess.privacy.engine.runtime import DetectorSet
from app.services.preprocess.privacy.engine.types import Region
from app.services.preprocess.privacy.schemas import PrivacyConfig
from app.services.preprocess.privacy.stage import PrivacyStage
from app.shared.types import BBox, Item
from tests.support import create_import, file_ids, make_ctx, make_definition

BASE = "/api/v1/preprocess/privacy"


class FixedDetector:
    """Returns the same regions for every image; can be told to raise."""

    def __init__(self, regions: list[Region], fail: bool = False) -> None:
        self.regions = regions
        self.fail = fail
        self.calls = 0

    def detect(self, image: np.ndarray) -> list[Region]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("net exploded")
        return self.regions


FACE = Region(BBox(30, 20, 90, 80), 0.93)
PLATE = Region(BBox(100, 90, 150, 110), 0.88, quad=((100, 90), (150, 90), (150, 110), (100, 110)))


@pytest.fixture
def fake_detectors() -> Iterator[DetectorSet]:
    """Install a loader that serves fixed fake detectors and remove it afterwards."""
    detectors = DetectorSet(face=FixedDetector([FACE]), plate=FixedDetector([PLATE]))

    def loader(settings: Settings, targets: Any, face: FaceParams, plate: PlateParams) -> DetectorSet:
        return DetectorSet(
            face=detectors.face if "face" in targets else None, plate=detectors.plate if "plate" in targets else None
        )

    runtime.set_loader(loader)
    yield detectors
    runtime.set_loader(None)


def noisy_scene(width: int = 200, height: int = 150) -> np.ndarray:
    """A textured image so blurred regions are measurably different."""
    return np.random.default_rng(1).integers(0, 256, (height, width, 3), dtype=np.uint8)


def fake_fetch(payloads: dict[str, bytes]) -> Any:
    """A fetcher that serves bytes per URL without touching the network."""

    def fetch(url: str) -> Iterator[bytes]:
        for name, data in payloads.items():
            if url.endswith(name):
                yield data[: len(data) // 2]
                yield data[len(data) // 2 :]
                return
        raise OSError(f"no fake payload for {url}")

    return fetch


def test_download_records_sha256_and_flags_tampering(settings: Settings) -> None:
    """PV-01: first download stores the file and its hash; editing the file makes the state `corrupt`."""
    data = b"onnx-bytes-" * 50
    models.clear_status()
    assert models.model_state(settings, "face") == ("not_downloaded", None)
    models.download(settings, "face", fake_fetch({models.SPECS["face"].filename: data}))
    assert models.model_state(settings, "face") == ("ready", None)
    assert models.recorded_sha256(settings, "face") == hashlib.sha256(data).hexdigest()
    entry = models.read_manifest(settings)["yunet-face"]
    assert entry["bytes"] == len(data) and entry["license"] == "MIT" and "huggingface.co/opencv" in str(entry["url"])
    models.model_path(settings, "face").write_bytes(b"tampered")
    state, error = models.model_state(settings, "face")
    assert state == "corrupt" and error and "sha256" in error


def test_changed_source_is_refused_after_the_first_download(settings: Settings) -> None:
    """A second download whose bytes differ from the recorded hash is an error and keeps the first file."""
    name = models.SPECS["plate"].filename
    models.clear_status()
    models.download(settings, "plate", fake_fetch({name: b"first" * 40}))
    models.download(settings, "plate", fake_fetch({name: b"second" * 40}))
    state, error = models.model_state(settings, "plate")
    assert state == "error" and error and "changed" in error
    assert models.model_path(settings, "plate").read_bytes() == b"first" * 40
    assert not list(models.models_dir(settings).glob("*.part"))
    models.clear_status()


def test_failed_download_becomes_an_error_state_without_partial_files(settings: Settings) -> None:
    """Network failures are stored as `error`, never raised, and no `.part` file is left."""
    models.clear_status()
    models.download(settings, "face", fake_fetch({}))
    state, error = models.model_state(settings, "face")
    assert state == "error" and "no fake payload" in str(error)
    assert not list(models.models_dir(settings).glob("*"))[1:]
    models.clear_status()


def test_targets_and_confirmed_download_route(
    api: TestClient, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Targets list state and licences; the download needs `confirm`, then runs and the state becomes ready."""
    models.clear_status()
    payloads = {spec.filename: spec.model_id.encode() * 100 for spec in models.SPECS.values()}
    monkeypatch.setattr(models, "_http_fetch", fake_fetch(payloads))
    listed = api.get(f"{BASE}/targets").json()
    states = {i["id"]: i for i in listed["items"]}
    assert states["face"]["state"] == "not_downloaded" and states["face"]["license"] == "MIT"
    assert states["plate"]["license"] == "Apache-2.0" and states["face"]["defaults"]["score_threshold"] == 0.6
    assert "does not guarantee anonymity" in listed["note"]
    refused = api.post(f"{BASE}/models/download", json={})
    assert refused.status_code == 422 and refused.json()["error"]["code"] == "confirmation_required"
    assert len(refused.json()["error"]["details"]["files"]) == 2
    accepted = api.post(f"{BASE}/models/download", json={"confirm": True, "targets": ["face"]})
    assert accepted.status_code == 202 and accepted.json()["targets"] == ["face"]
    after = {i["id"]: i for i in api.get(f"{BASE}/targets").json()["items"]}
    assert after["face"]["state"] == "ready" and len(after["face"]["sha256"]) == 64
    assert after["plate"]["state"] == "not_downloaded"
    models.clear_status()


def make_ref(api: TestClient, settings: Settings) -> dict[str, str]:
    """Import one noisy image and return its ref."""
    import_id = create_import(settings, [], arrays={"street.png": noisy_scene()})
    return {"import_id": import_id, "file_id": file_ids(api, import_id)["street.png"]}


def test_detect_and_preview_report_missing_models_with_the_target(api: TestClient, settings: Settings) -> None:
    """Without weights both routes answer `409 privacy_model_missing` naming the target."""
    models.clear_status()
    image = make_ref(api, settings)
    response = api.post(f"{BASE}/detect", json={"image": image, "targets": ["plate"]})
    assert response.status_code == 409 and response.json()["error"]["code"] == "privacy_model_missing"
    assert response.json()["error"]["details"] == {"target": "plate", "state": "not_downloaded"}
    assert api.post(f"{BASE}/preview", json={"image": image}).status_code == 409


def test_detect_route_returns_boxes_only(api: TestClient, settings: Settings, fake_detectors: DetectorSet) -> None:
    """Faces and plates come back with boxes, scores and plate corners."""
    body = api.post(f"{BASE}/detect", json={"image": make_ref(api, settings)}).json()
    assert body["faces"] == [{"box": [30.0, 20.0, 90.0, 80.0], "score": 0.93, "quad": None}]
    assert body["plates"][0]["quad"] == [[100.0, 90.0], [150.0, 90.0], [150.0, 110.0], [100.0, 110.0]]
    only_faces = api.post(f"{BASE}/detect", json={"image": make_ref(api, settings), "targets": ["face"]}).json()
    assert only_faces["plates"] == []


def test_preview_blurs_inside_and_overlay_keeps_pixels(
    api: TestClient, settings: Settings, fake_detectors: DetectorSet
) -> None:
    """The after image differs only near the boxes; the overlay is the unblurred image plus drawn rectangles."""
    body = api.post(f"{BASE}/preview", json={"image": make_ref(api, settings)}).json()
    assert body["stats"]["faces"] == 1 and body["stats"]["plates"] == 1

    def fetch(url: str) -> np.ndarray:
        return cv2.imdecode(np.frombuffer(api.get(url).content, np.uint8), cv2.IMREAD_COLOR)

    before, after, overlay = fetch(body["before_url"]), fetch(body["after_url"]), fetch(body["overlay_url"])
    changed = np.abs(before.astype(int) - after.astype(int)).sum(axis=2) > 60
    assert changed[20:80, 30:90].mean() > 0.5 and not changed[0:10, :].any()
    drawn = np.abs(before.astype(int) - overlay.astype(int)).sum(axis=2) > 60
    assert drawn.any() and not drawn[40:60, 50:70].any(), "the overlay draws outlines only"


def make_items(directory: Path, count: int = 2) -> list[Item]:
    """JPEG items as the validate stage leaves them."""
    directory.mkdir(parents=True, exist_ok=True)
    items = []
    for number in range(count):
        path = directory / f"s{number}.jpg"
        cv2.imwrite(str(path), noisy_scene(), [cv2.IMWRITE_JPEG_QUALITY, 98])
        items.append(Item(item_id=f"i{number}", source_id=f"i{number}", name=path.name, path=str(path)))
    return items


def test_stage_blurs_counts_and_logs_per_image(tmp_path: Path, fake_detectors: DetectorSet) -> None:
    """PV-05: the file is rewritten with the box blurred, history and logs carry the counts."""
    items = make_items(tmp_path / "src")
    original = cv2.imread(items[0].path)
    ctx, _ = make_ctx(tmp_path, [])
    config = PrivacyConfig.model_validate({"save_masks": True})
    PrivacyStage(config).run(ctx, items)
    after = cv2.imread(items[0].path)
    assert "01-privacy" in items[0].path
    assert float(np.abs(after[20:80, 30:90].astype(int) - original[20:80, 30:90]).mean()) > 30
    assert float(np.abs(after[0:15, 0:25].astype(int) - original[0:15, 0:25]).mean()) < 15
    assert items[0].history[-1]["faces"] == 1 and items[0].history[-1]["plates"] == 1
    log = (ctx.job_dir / "logs" / "privacy.txt").read_text()
    assert "s0.jpg" in log and "s1.jpg" in log and "faces 1, plates 1 blurred" in log
    assert "Privacy: 2 faces, 2 plates blurred in 2 images" in log
    rows = (ctx.job_dir / "logs" / "privacy_boxes.jsonl").read_text().splitlines()
    assert len(rows) == 2 and '"faces": [[30, 20, 90, 80]]' in rows[0]


def test_stage_leaves_images_without_detections_untouched(tmp_path: Path) -> None:
    """Nothing found means the same file, and the log still says so."""
    runtime.set_loader(lambda *_: DetectorSet(face=FixedDetector([]), plate=FixedDetector([])))
    try:
        items = make_items(tmp_path / "src", 1)
        before = items[0].path
        ctx, _ = make_ctx(tmp_path, [])
        PrivacyStage(PrivacyConfig()).run(ctx, items)
        assert items[0].path == before
        assert "faces 0, plates 0 blurred" in (ctx.job_dir / "logs" / "privacy.txt").read_text()
    finally:
        runtime.set_loader(None)


def test_detector_failure_warns_and_keeps_the_item(tmp_path: Path) -> None:
    """A failing detector is a warning per image; the job continues and the item stays `ok`."""
    runtime.set_loader(lambda *_: DetectorSet(face=FixedDetector([], fail=True), plate=FixedDetector([PLATE])))
    try:
        items = make_items(tmp_path / "src", 1)
        ctx, _ = make_ctx(tmp_path, [])
        PrivacyStage(PrivacyConfig()).run(ctx, items)
        assert items[0].status == "ok" and items[0].history[-1]["plates"] == 1
        text = (ctx.job_dir / "logs" / "privacy.txt").read_text()
        assert "WARN" in text and "face detector failed: net exploded" in text
    finally:
        runtime.set_loader(None)


def test_plan_and_run_fail_clearly_without_models(tmp_path: Path, settings: Settings) -> None:
    """Planning answers 409 `privacy_model_missing`; running raises a `StageFailure` with the same code."""
    models.clear_status()
    from app.core.errors import ApiError

    stage = PrivacyStage(PrivacyConfig(targets=["face"]))
    with pytest.raises(ApiError) as planned:
        stage.plan(PlanContext(settings=settings), 3)
    assert planned.value.code == "privacy_model_missing" and planned.value.details == {
        "target": "face",
        "state": "not_downloaded",
    }
    ctx, _ = make_ctx(tmp_path, [], settings=settings)
    with pytest.raises(StageFailure) as failed:
        stage.run(ctx, make_items(tmp_path / "src", 1))
    assert failed.value.code == "privacy_model_missing"


def test_pipeline_with_privacy_exports_the_blurred_image(tmp_path: Path, fake_detectors: DetectorSet) -> None:
    """PV-05 pipeline test: privacy sits after validate and the dataset image carries the blur."""
    source = tmp_path / "in"
    source.mkdir()
    cv2.imwrite(str(source / "street.png"), noisy_scene())
    ctx, _ = make_ctx(tmp_path, [source / "street.png"])
    result = run_pipeline(make_definition(pre=[StageSpec(name="privacy", config={"targets": ["face"]})]), ctx)
    assert result.summary["processed_images"] == 1
    exported = cv2.imread(str(ctx.job_dir / "dataset" / "train" / "images" / "street.jpg"))
    original = noisy_scene()
    assert float(np.abs(exported[20:80, 30:90].astype(int) - original[20:80, 30:90]).mean()) > 30
    assert fake_detectors.plate is not None and fake_detectors.plate.calls == 0  # type: ignore[attr-defined]
