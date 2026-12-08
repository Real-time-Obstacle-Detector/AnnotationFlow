"""WR-18, WR-20, WR-21, LM-20, LM-21: open-vocabulary prompts, SAM refinement and ONNX export.

The runners are exercised with stand-in frameworks and a fake host; no torch or transformers is needed.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.db import get_engine, session_scope
from app.services.models.cache import installed, store
from app.services.models.catalog import loader
from app.services.models.catalog.models import ModelRecord
from app.services.models.detect.refine import accept
from app.services.models.export import controller as export
from app.services.models.runtimes.installer import copy_host_code, refresh_host_code
from app.shared.bbox import iou
from app.shared.types import BBox, Detection
from runtimes.datatypes import PredictParams
from runtimes.spec import RuntimeSpec
from runtimes.wrappers import openvocab_runners
from runtimes.wrappers.base import ModelLoadError, UnsupportedOperation
from runtimes.wrappers.sam_runner import SamRefiner, mask_box
from runtimes.wrappers.ultralytics_runner import UltralyticsRunner
from tests.support import make_definition
from tests.support_catalog import entry, write_catalog
from tests.support_models import build_yolo_v8_onnx
from tests.test_custom_api import fake_runtime

BASE = "/api/v1"
FILES = {"weights.bin": b"0123456789"}


@pytest.fixture
def catalog(tmp_path: Path) -> Iterator[None]:
    opened = {"task": "open_vocab_detect", "classes": [], "input": None, "output": None}
    loader.set_catalog_path(
        write_catalog(
            tmp_path / "catalog.json",
            entry("words", FILES, format="hf_grounding_dino", primary=".", **opened),
            entry("world", FILES, format="ultralytics_pt", variant="world", primary="weights.bin", **opened),
            entry("sam", FILES, format="hf_sam2", primary=".", **{**opened, "task": "segment_assist"}),
            entry("coco", FILES, format="ultralytics_pt"),
        )
    )
    yield
    loader.set_catalog_path(None)


def install_model(settings: Settings, catalog_id: str) -> str:
    """Pretend a catalog model was downloaded."""
    found = loader.find(catalog_id)
    assert found is not None
    folder = store.model_dir(settings, found)
    folder.mkdir(parents=True)
    for name, data in FILES.items():
        (folder / name).write_bytes(data)
    with session_scope(get_engine(settings)) as session:
        record = ModelRecord(
            id=f"mdl_{catalog_id}",
            origin="catalog",
            catalog_id=catalog_id,
            name=found.name,
            format=found.format,
            runtime=found.runtime,
        )
        session.add(record)
        store.mark_ready(session, settings, found, record)
    fake_runtime(settings, found.runtime)
    return str(record.id)


def job_code(api: TestClient, detect: dict[str, Any]) -> str:
    reply = api.post(f"{BASE}/jobs/plan", json=make_definition(detect=detect).model_dump(mode="json"))
    return str(reply.json().get("error", {}).get("code", reply.status_code))


def test_open_vocabulary_models_need_prompts_and_pass_them_as_classes(
    api: TestClient, settings: Settings, catalog: None
) -> None:
    install_model(settings, "words")
    assert job_code(api, {"model_ref": "catalog:words"}) == "prompts_required"
    assert job_code(api, {"model_ref": "catalog:words", "prompts": [" "]}) == "prompts_required"
    assert job_code(api, {"model_ref": "catalog:words", "prompts": ["stairs"]}) == "200"
    model = installed.resolve(
        settings, get_engine(settings), "catalog:words", [" Stairs ", "stairs", "fire  hydrant"], 0.4
    )
    assert model.payload["classes"] == ["Stairs", "fire hydrant"] and model.spec.class_list == model.payload["classes"]
    assert model.payload["extra"] == {"text_threshold": 0.4}
    install_model(settings, "world")
    world = installed.resolve(settings, get_engine(settings), "catalog:world", ["person"])
    assert world.payload["extra"] == {"open_vocab": "world"} and world.payload["classes"] == ["person"]
    body = api.get(f"{BASE}/models/catalog/words/classes").json()
    assert body["kind"] == "open" and body["names"] == []


def test_sam_is_only_a_refiner(api: TestClient, settings: Settings, catalog: None) -> None:
    install_model(settings, "sam")
    install_model(settings, "words")
    assert job_code(api, {"model_ref": "catalog:sam"}) == "not_a_detector"
    words = {"model_ref": "catalog:words", "prompts": ["a"]}
    assert job_code(api, {**words, "refine": "sam"}) == "200"
    assert job_code(api, {**words, "refine": "coco"}) == "not_a_refiner"
    assert job_code(api, {"model_ref": "roboflow:default", "refine": "nothing"}) == "not_a_refiner"


def test_refined_box_is_kept_only_when_it_overlaps() -> None:
    old = Detection(class_name="a", class_id=0, score=0.5, x1=10, y1=10, x2=50, y2=50)
    assert accept(old, [12, 12, 48, 49], 100, 100).box == BBox(12, 12, 48, 49)
    assert accept(old, [60, 60, 90, 90], 100, 100) == old  # SAM jumped to another object
    assert accept(old, [10, 10, 20, 20], 100, 100) == old
    assert accept(old, None, 100, 100) == old
    assert iou(BBox(0, 0, 10, 10), BBox(0, 0, 10, 5)) == 0.5 and iou(BBox(0, 0, 0, 0), BBox(0, 0, 0, 0)) == 0.0


def test_mask_box_is_tight() -> None:
    mask = np.zeros((10, 20), bool)
    assert mask_box(mask) is None
    mask[2:5, 3:9] = True
    assert mask_box(mask) == [3.0, 2.0, 9.0, 5.0]
    runner = SamRefiner(RuntimeSpec.from_dict({"format": "hf_sam2", "path": "x"}), "cpu", lambda _m: None)
    with pytest.raises(UnsupportedOperation):
        runner.predict(np.zeros((2, 2, 3), np.uint8), PredictParams())


def test_returned_phrases_map_back_to_prompts() -> None:
    prompts = ["person", "traffic light", "light"]
    assert openvocab_runners.match_prompt("Person.", prompts) == 0
    assert openvocab_runners.match_prompt("traffic", prompts) == 1
    assert openvocab_runners.match_prompt("a red traffic light", prompts) == 1
    assert openvocab_runners.match_prompt("", prompts) is None
    assert openvocab_runners.match_prompt("zebra", prompts) is None


def test_open_vocabulary_results_are_clipped_filtered_and_suppressed() -> None:
    class Fixed(openvocab_runners.OpenVocabRunner):
        name = "fixed"

        def detect(self, image: Any, size: tuple[int, int], params: PredictParams) -> list[Any]:
            assert size == (40, 80)
            return [([-5, -5, 30, 30], 0.9, 0), ([-4, -4, 31, 31], 0.8, 0), ([50, 10, 200, 60], 0.7, 1)]

    spec = RuntimeSpec.from_dict({"format": "hf_owlv2", "path": "x", "classes": ["a", "b"]})
    runner = Fixed(spec, "cpu", lambda _m: None)
    image = np.zeros((40, 80, 3), np.uint8)
    found = runner.predict(image, PredictParams(iou=0.5))
    assert [(d.name, d.x1, d.y1, d.x2, d.y2) for d in found] == [("a", 0, 0, 30, 30), ("b", 50, 10, 80, 40)]
    assert [d.name for d in runner.predict(image, PredictParams(class_ids=(1,)))] == ["b"]
    runner.set_vocabulary(["c"])
    assert runner.class_names == ["c"]


def test_ultralytics_open_vocabulary_sets_classes_from_a_local_encoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    updates: list[dict[str, Any]] = []
    classes: list[list[str]] = []
    model = types.SimpleNamespace(names={0: "x"}, set_classes=lambda names: classes.append(names))
    fake = types.SimpleNamespace(YOLO=lambda _p: model, settings=types.SimpleNamespace(update=updates.append))
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    monkeypatch.setattr(UltralyticsRunner, "warmup", lambda self, size: 1.0)
    data = {"format": "ultralytics_pt", "path": str(tmp_path / "w.pt"), "classes": ["tree"]}
    runner = UltralyticsRunner(
        RuntimeSpec.from_dict({**data, "extra": {"open_vocab": "world"}}), "cpu", lambda _m: None
    )
    assert runner.load().classes == ["tree"] and classes == [["tree"]]
    assert {"weights_dir": str(tmp_path)} in updates
    closed = UltralyticsRunner(RuntimeSpec.from_dict(data), "cpu", lambda _m: None)
    closed.load()
    with pytest.raises(UnsupportedOperation):
        closed.set_vocabulary(["a"])
    with pytest.raises(ModelLoadError):
        UltralyticsRunner(
            RuntimeSpec.from_dict({**data, "classes": None, "extra": {"open_vocab": "world"}}), "cpu", print
        ).load()


def test_installed_host_code_is_refreshed_after_an_app_update(tmp_path: Path) -> None:
    assert refresh_host_code(tmp_path / "code") is False  # nothing installed
    copy_host_code(tmp_path / "code")
    assert refresh_host_code(tmp_path / "code") is False
    (tmp_path / "code" / "runtimes" / ".digest").write_text("older")
    assert refresh_host_code(tmp_path / "code") is True


def test_export_adds_the_onnx_file_as_a_new_model(
    api: TestClient, settings: Settings, catalog: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_id = install_model(settings, "coco")

    def fake_run(_settings: Settings, _engine: Any, model: Any, request: Any, staging: Path) -> Any:
        assert model.name == "Test coco" and request.imgsz == 320
        return build_yolo_v8_onnx(staging / "weights.onnx"), {}, ["person", "stairs"]

    monkeypatch.setattr(export, "_run", fake_run)
    export.set_executor(lambda work: work())
    try:
        started = api.post(f"{BASE}/models/{model_id}/export-onnx", json={"imgsz": 320})
        assert started.status_code == 202
        status = api.get(f"{BASE}/models/exports/{started.json()['export_id']}").json()
        assert status["status"] == "completed", status
        added = api.get(f"{BASE}/models/{status['model_id']}").json()
        assert added["format"] == "onnx" and added["origin"] == "custom" and "Apache-2.0" in added["notes"]
        assert added["name"] == "Test coco (ONNX)" and added["classes"] == ["person", "stairs"]
        refused = api.post(f"{BASE}/models/{status['model_id']}/export-onnx")
        assert refused.status_code == 422 and refused.json()["error"]["code"] == "export_not_supported"
    finally:
        export.set_executor(None)
    install_model(settings, "sam")
    assert api.post(f"{BASE}/models/mdl_sam/export-onnx").status_code == 422
    assert api.post(f"{BASE}/models/mdl_none/export-onnx").status_code == 404
    assert api.get(f"{BASE}/models/exports/exp_none").status_code == 404
