"""CM-05, CM-07, CM-08, WR-14, WR-15: register models over HTTP and run them end to end.

The ONNX path is real: a tiny model, the real runtime host (in the test interpreter), `OnnxRunner`, the decoder,
the detect stage and the YOLO export. Only the installed runtime env is faked.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.db import get_engine
from app.services.models.custom import controller
from app.services.models.runtimes import hosts, paths
from app.worker.pipeline_worker import PipelineWorker
from tests.support import create_import, file_ids, make_definition
from tests.support_models import build_yolo_v8_onnx

BASE = "/api/v1/models"


def fake_runtime(settings: Settings, name: str = "rt-onnx") -> None:
    """Make an env look installed: the marker and an interpreter file. Hosts are started by `local_hosts`."""
    python = paths.venv_python(settings, name)
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text("")
    marker = {"protocol": 1, "python": "3.12", "packages": {}, "devices": ["cpu"], "accelerator": "cpu"}
    paths.ready_marker(settings, name).write_text(json.dumps(marker))


@pytest.fixture
def onnx_file(tmp_path: Path) -> Path:
    return build_yolo_v8_onnx(tmp_path / "source" / "tiny.onnx")


@pytest.fixture
def ready(settings: Settings, local_hosts: None) -> Iterator[None]:
    fake_runtime(settings)
    yield


def register(api: TestClient, path: Path, name: str = "Tiny", **body: Any) -> str:
    """Inspect a path, then register it with the suggested spec."""
    suggestion = api.post(f"{BASE}/custom/inspect", json={"path": str(path)}).json()["suggested_spec"]
    reply = api.post(f"{BASE}/custom", json={"path": str(path), "spec": {**suggestion, "name": name}, **body})
    assert reply.status_code == 201, reply.text
    return str(reply.json()["model_id"])


def code_of(reply: Any) -> str:
    return str(reply.json()["error"]["code"])


def test_inspect_suggests_a_complete_spec(api: TestClient, onnx_file: Path) -> None:
    body = api.post(f"{BASE}/custom/inspect", json={"path": str(onnx_file)}).json()
    assert body["format"] == "onnx" and body["runtime"] == "rt-onnx" and body["runtime_status"] == "missing"
    assert body["facts"]["classes"] == ["person", "stairs"]
    spec = body["suggested_spec"]
    assert spec["input"]["size"] == [64, 64] and spec["input"]["layout"] == "nchw"
    assert spec["output"]["layout"] == "yolo_v8" and body["confidence"] == {"format": "certain", "layout": "certain"}
    assert body["needs_code_trust"] is False


def test_inspect_errors(api: TestClient, tmp_path: Path) -> None:
    missing = api.post(f"{BASE}/custom/inspect", json={"path": str(tmp_path / "none.onnx")})
    assert missing.status_code == 404 and code_of(missing) == "path_not_found"
    junk = tmp_path / "junk.bin2"
    junk.write_text("hello")
    unknown = api.post(f"{BASE}/custom/inspect", json={"path": str(junk)})
    assert unknown.status_code == 415 and code_of(unknown) == "format_unknown"


def test_register_copies_pins_and_lists(api: TestClient, settings: Settings, onnx_file: Path) -> None:
    model_id = register(api, onnx_file)
    folder = settings.effective_models_dir / "custom" / model_id
    assert (folder / "tiny.onnx").is_file() and (folder / "manifest.json").is_file()
    [item] = api.get(f"{BASE}/installed").json()["items"]
    assert item["state"] == "ready" and item["storage"] == "copy" and item["classes"] == ["person", "stairs"]
    onnx_file.unlink()  # a copy does not depend on the original
    assert api.get(f"{BASE}/{model_id}").json()["state"] == "ready"

    yaml_text = api.get(f"{BASE}/custom/{model_id}/model.yaml").text
    assert "model: tiny.onnx" in yaml_text and "sha256" in yaml_text
    parsed = api.post(f"{BASE}/custom/spec/parse", files={"file": ("model.yaml", yaml_text)})
    assert parsed.status_code == 200 and parsed.json()["spec"]["name"] == "Tiny"
    broken = api.post(f"{BASE}/custom/spec/parse", files={"file": ("model.yaml", "name: x\nformat: nope\n")})
    assert broken.status_code == 422 and broken.json()["error"]["details"]["errors"][0]["line"] == 2

    assert api.delete(f"{BASE}/{model_id}").status_code == 204
    assert not folder.exists() and api.get(f"{BASE}/installed").json()["items"] == []
    assert api.get(f"{BASE}/{model_id}").status_code == 404


def test_register_rejects_bad_specs(api: TestClient, onnx_file: Path) -> None:
    register(api, onnx_file)
    spec = api.post(f"{BASE}/custom/inspect", json={"path": str(onnx_file)}).json()["suggested_spec"]
    taken = api.post(f"{BASE}/custom", json={"path": str(onnx_file), "spec": {**spec, "name": "Tiny"}})
    assert taken.status_code == 409 and code_of(taken) == "name_taken"
    empty = api.post(f"{BASE}/custom", json={"path": str(onnx_file), "spec": {**spec, "name": "b", "classes": []}})
    assert empty.status_code == 422 and code_of(empty) == "spec_invalid"
    wrong = {**spec, "name": "c", "format": "tflite", "runtime": "rt-tf"}
    mismatch = api.post(f"{BASE}/custom", json={"path": str(onnx_file), "spec": wrong})
    assert mismatch.status_code in (415, 422)


def test_linked_model_breaks_on_change_until_confirmed(api: TestClient, onnx_file: Path) -> None:
    model_id = register(api, onnx_file, link_mode="link")
    build_yolo_v8_onnx(onnx_file, names={0: "car", 1: "bus"})
    onnx_file.write_bytes(onnx_file.read_bytes() + b"\x00")
    item = api.get(f"{BASE}/{model_id}").json()
    assert item["state"] == "broken" and "changed" in item["state_reason"]
    assert api.post(f"{BASE}/{model_id}/verify", json={}).json()["state"] == "broken"
    onnx_file.write_bytes(onnx_file.read_bytes()[:-1])
    assert api.post(f"{BASE}/{model_id}/verify", json={"accept_changes": True}).json()["state"] == "ready"
    onnx_file.unlink()
    assert api.get(f"{BASE}/{model_id}").json()["state"] == "missing"
    assert api.delete(f"{BASE}/{model_id}").status_code == 204


def test_adapter_needs_trust_and_stays_pinned(api: TestClient, tmp_path: Path) -> None:
    import zipfile

    weights = tmp_path / "weights.pt"
    with zipfile.ZipFile(weights, "w") as archive:
        archive.writestr("a/data.pkl", b"\x80\x02ccollections\nOrderedDict\n)R.")
    bare = api.post(f"{BASE}/custom/inspect", json={"path": str(weights)})
    assert bare.status_code == 422 and code_of(bare) == "state_dict_needs_adapter"

    adapter = tmp_path / "my_adapter.py"
    adapter.write_text("raise SystemExit('the API must never import me')\n")
    inspected = api.post(f"{BASE}/custom/inspect", json={"path": str(weights), "adapter_path": str(adapter)}).json()
    assert inspected["format"] == "torch_adapter" and inspected["adapter"]["total_lines"] == 1
    sha = inspected["adapter"]["sha256"]
    body = {
        "path": str(weights),
        "adapter_path": str(adapter),
        "spec": {**inspected["suggested_spec"], "classes": ["person"]},
    }
    refused = api.post(f"{BASE}/custom", json=body)
    assert refused.status_code == 400 and code_of(refused) == "adapter_not_trusted"
    stale = api.post(f"{BASE}/custom", json={**body, "adapter_trust": {"sha256": "0" * 64, "confirmed": True}})
    assert code_of(stale) == "adapter_not_trusted"
    done = api.post(f"{BASE}/custom", json={**body, "adapter_trust": {"sha256": sha, "confirmed": True}})
    assert done.status_code == 201, done.text
    model_id = done.json()["model_id"]
    shown = api.get(f"{BASE}/custom/{model_id}/adapter").json()
    assert shown["sha256"] == sha

    Path(shown["path"]).write_text("print('tampered')\n")
    assert api.post(f"{BASE}/{model_id}/verify", json={}).json()["state"] == "broken"
    accept = api.post(f"{BASE}/{model_id}/verify", json={"accept_changes": True})
    assert accept.status_code == 400 and code_of(accept) == "adapter_not_trusted"
    new_sha = api.get(f"{BASE}/custom/{model_id}/adapter").json()["sha256"]
    trusted = {"accept_changes": True, "adapter_trust": {"sha256": new_sha, "confirmed": True}}
    assert api.post(f"{BASE}/{model_id}/verify", json=trusted).json()["state"] == "ready"


def test_pickled_checkpoints_need_the_code_opt_in(api: TestClient, tmp_path: Path) -> None:
    import zipfile

    checkpoint = tmp_path / "yolo.pt"
    with zipfile.ZipFile(checkpoint, "w") as archive:
        archive.writestr("a/data.pkl", b"\x80\x02cultralytics.nn.tasks\nDetectionModel\n.")
    inspected = api.post(f"{BASE}/custom/inspect", json={"path": str(checkpoint), "deep": True}).json()
    assert inspected["needs_code_trust"] and inspected["warnings"]
    body = {"path": str(checkpoint), "spec": {**inspected["suggested_spec"], "classes": ["person"]}}
    refused = api.post(f"{BASE}/custom", json=body)
    assert refused.status_code == 400 and code_of(refused) == "code_not_trusted"
    assert api.post(f"{BASE}/custom", json={**body, "trust_code": True}).status_code == 201


def test_upload_then_register_cleans_the_staging_folder(api: TestClient, settings: Settings, onnx_file: Path) -> None:
    uploaded = api.post(f"{BASE}/custom/upload", files={"file": ("up.onnx", onnx_file.read_bytes())}).json()
    staged = Path(uploaded["path"])
    spec = api.post(f"{BASE}/custom/inspect", json={"path": str(staged)}).json()["suggested_spec"]
    linked = api.post(f"{BASE}/custom", json={"path": str(staged), "spec": spec, "link_mode": "link"})
    assert code_of(linked) == "link_not_possible"
    assert api.post(f"{BASE}/custom", json={"path": str(staged), "spec": spec}).status_code == 201
    assert not staged.exists()


def test_large_copies_finish_in_the_background(api: TestClient, onnx_file: Path) -> None:
    pending: list[Any] = []
    controller.set_copy_policy(pending.append, threshold_bytes=10)
    try:
        spec = api.post(f"{BASE}/custom/inspect", json={"path": str(onnx_file)}).json()["suggested_spec"]
        reply = api.post(f"{BASE}/custom", json={"path": str(onnx_file), "spec": spec})
        assert reply.status_code == 202 and reply.json()["state"] == "copying"
        model_id = reply.json()["model_id"]
        assert api.get(f"{BASE}/{model_id}").json()["state"] == "copying"
        pending.pop()()
        assert api.get(f"{BASE}/{model_id}").json()["state"] == "ready"
    finally:
        controller.set_copy_policy()


def test_jobs_are_refused_until_the_runtime_is_installed(api: TestClient, settings: Settings, onnx_file: Path) -> None:
    model_id = register(api, onnx_file)
    import_id = create_import(settings, ["a.png"])
    stages = make_definition(detect={"model_ref": f"custom:{model_id}"}).model_dump(mode="json")["stages"]
    request = {"source": {"import_id": import_id}, "stages": stages}
    refused = api.post("/api/v1/jobs", json=request)
    assert refused.status_code == 409 and code_of(refused) == "runtime_missing"
    assert refused.json()["error"]["details"]["runtime"] == "rt-onnx"
    unknown = {**request, "stages": make_definition(detect={"model_ref": "custom:mdl_x"}).model_dump()["stages"]}
    assert code_of(api.post("/api/v1/jobs", json=unknown)) == "model_not_found"
    fake_runtime(settings)
    job_id = api.post("/api/v1/jobs", json=request).json()["job_id"]
    busy = api.delete(f"{BASE}/{model_id}")
    assert busy.status_code == 409 and code_of(busy) == "model_in_use"
    api.post(f"/api/v1/jobs/{job_id}/cancel")
    assert api.delete(f"{BASE}/{model_id}").status_code == 204


def test_custom_onnx_model_runs_a_job_to_a_yolo_dataset(
    api: TestClient, settings: Settings, ready: None, onnx_file: Path
) -> None:
    model_id = register(api, onnx_file)
    import_id = create_import(settings, ["a.png", "b.png"], size=(128, 64))
    stages = make_definition(detect={"model_ref": f"custom:{model_id}", "classes": ["person"]}).model_dump(mode="json")
    job_id = api.post("/api/v1/jobs", json={**stages, "source": {"import_id": import_id}}).json()["job_id"]
    PipelineWorker(settings, worker_id="t", engine=get_engine(settings)).run_once()
    job = api.get(f"/api/v1/jobs/{job_id}").json()
    assert job["status"] == "completed", job["summary"]
    dataset = settings.jobs_dir / job_id
    labels = sorted(dataset.rglob("labels/*.txt"))
    assert len(labels) == 2
    # (32, 32, 16, 8) in a 64 px letterbox of a 128x64 image is x 48..80, y 24..40
    assert labels[0].read_text().split() == ["0", "0.500000", "0.500000", "0.250000", "0.250000"]
    assert "person" in next(iter(dataset.rglob("data.yaml"))).read_text()
    assert api.get("/api/v1/runtimes/hosts").json()["items"][0]["model_id"] == model_id


def test_a_dead_runtime_fails_the_job(
    api: TestClient, settings: Settings, ready: None, onnx_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.services.models.runtimes.host_client import HostCrashed, RuntimeHostClient

    model_id = register(api, onnx_file)
    import_id = create_import(settings, ["a.png", "b.png"])
    stages = make_definition(detect={"model_ref": f"custom:{model_id}"}).model_dump(mode="json")
    job_id = api.post("/api/v1/jobs", json={**stages, "source": {"import_id": import_id}}).json()["job_id"]

    def dead(*_args: Any) -> Any:
        raise HostCrashed("gone")

    monkeypatch.setattr(RuntimeHostClient, "predict", dead)
    PipelineWorker(settings, worker_id="t", engine=get_engine(settings)).run_once()
    job = api.get(f"/api/v1/jobs/{job_id}").json()
    assert job["status"] == "failed" and job["summary"]["error_code"] == "runtime_crashed"


def test_model_test_and_detect_preview(api: TestClient, settings: Settings, ready: None, onnx_file: Path) -> None:
    model_id = register(api, onnx_file)
    import_id = create_import(settings, ["a.png"], size=(128, 64))
    file_id = file_ids(api, import_id)["a.png"]

    body = api.post(f"{BASE}/{model_id}/test", json={"import_id": import_id, "file_id": file_id}).json()
    assert [d["class_name"] for d in body["detections"]] == ["person", "stairs"]
    assert body["detections"][0]["box"] == pytest.approx([48, 24, 80, 40])
    assert body["image"] == {"width": 128, "height": 64} and body["device"] in ("cpu", "coreml")
    assert api.get(body["overlay_url"]).headers["content-type"] == "image/webp"

    image = (settings.home / "src" / "a.png").read_bytes()
    uploaded = api.post(
        f"{BASE}/{model_id}/test", files={"file": ("x.png", image)}, data={"params": '{"conf": 0.85}'}
    ).json()
    assert [d["class_name"] for d in uploaded["detections"]] == ["person"]

    preview = {"model_ref": f"custom:{model_id}", "image": {"import_id": import_id, "file_id": file_id}}
    assert api.post("/api/v1/detect/preview", json=preview).status_code == 200
    unknown = api.post("/api/v1/detect/preview", json={**preview, "params": {"classes": ["dragon"]}})
    assert unknown.status_code == 422 and unknown.json()["error"]["details"]["unknown"] == ["dragon"]
    assert api.post(f"{BASE}/{model_id}/test", content=b"{nope").status_code == 422

    [host] = hosts.list_hosts(settings)
    assert api.delete(f"{BASE}/{model_id}").status_code == 204
    assert hosts.list_hosts(settings) == [] and host["model_id"] == model_id
