"""LM-01, LM-07 to LM-10, LM-23: catalog routes, the download states, tokens, the cache and running a model."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.core.config import Settings
from app.core.db import get_engine
from app.core.secrets import vault
from app.services.models.catalog import loader
from app.services.models.downloads import controller, repository, runner
from app.worker.download_worker import DownloadWorker
from app.worker.pipeline_worker import PipelineWorker
from tests.support import create_import, make_definition
from tests.support_catalog import FakeProvider, entry, write_catalog
from tests.support_models import build_yolo_v8_onnx
from tests.test_custom_api import fake_runtime

FILES = {"model.onnx": b"0123456789abcdef", "extra.txt": b"more bytes here"}
TOKEN = "hf_" + "s3cr3tTOKEN" * 3
BASE = "/api/v1"


@pytest.fixture
def catalog(tmp_path: Path) -> Iterator[Path]:
    path = write_catalog(
        tmp_path / "catalog.json",
        entry("tiny", FILES, family="rod"),
        entry("gated", FILES, requires_token="huggingface", license={"spdx": "AGPL-3.0-only", "url": "u"}),
        entry("hidden", FILES, status="planned"),
        {"id": "broken-entry"},
    )
    loader.set_catalog_path(path)
    yield path
    loader.set_catalog_path(None)


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> FakeProvider:
    fake = FakeProvider(dict(FILES))
    monkeypatch.setattr(runner, "CONTROL_INTERVAL_S", 0.0)
    return fake


def start(api: TestClient, catalog_id: str = "tiny", **extra: Any) -> Any:
    return api.post(f"{BASE}/downloads", json={"catalog_id": catalog_id, "accept_license": True, **extra})


def work(settings: Settings, provider: FakeProvider, download_id: str, token: str | None = None) -> str:
    """Claim and run the queued download with the fake provider; returns the final status."""
    engine = get_engine(settings)
    assert repository.claim_next(engine) == download_id
    runner.run_download(
        settings, engine, download_id, SecretStr(token) if token else None, lambda _n: provider, backoff_s=0
    )
    row = repository.get(engine, download_id)
    return row.status if row else "gone"


def item(api: TestClient, catalog_id: str = "tiny") -> dict[str, Any]:
    return dict(api.get(f"{BASE}/models/catalog/{catalog_id}").json())


def code_of(reply: Any) -> str:
    return str(reply.json()["error"]["code"])


def test_catalog_hides_unpinned_and_invalid_entries_and_filters(api: TestClient, catalog: Path) -> None:
    body = api.get(f"{BASE}/models/catalog").json()
    assert [i["id"] for i in body["items"]] == ["tiny", "gated"] and body["total"] == 2
    assert [i["id"] for i in api.get(f"{BASE}/models/catalog?license=agpl").json()["items"]] == ["gated"]
    assert api.get(f"{BASE}/models/catalog?q=stairs").json()["total"] == 2
    assert api.get(f"{BASE}/models/catalog?q=dragon").json()["total"] == 0
    card = item(api)
    assert card["state"] == "not_downloaded" and card["tier"] is None and card["runtime_status"] == "missing"
    assert api.get(f"{BASE}/models/catalog/tiny/classes").json()["names"] == ["person", "stairs"]
    assert api.get(f"{BASE}/models/catalog/hidden").status_code == 404


def test_shipped_catalog_is_valid_and_every_visible_entry_is_pinned() -> None:
    raw = json.loads(loader.CATALOG_PATH.read_text())["models"]
    entries = loader.all_entries()
    assert len(entries) == len(raw) >= 38
    for found in loader.visible_entries():
        assert all(len(f.sha256) == 64 and f.size > 0 for f in found.files), found.id
        assert found.classes or found.task != "detect", found.id
        assert found.source_url.startswith("https://"), found.id
        assert all(f.remote.startswith("https://") for f in found.files if found.source.provider == "url"), found.id


def test_start_checks_licence_token_and_duplicates(api: TestClient, catalog: Path) -> None:
    refused = api.post(f"{BASE}/downloads", json={"catalog_id": "tiny"})
    assert refused.status_code == 400 and code_of(refused) == "license_not_accepted"
    assert code_of(start(api, "nope")) == "catalog_entry_not_found"
    assert code_of(start(api, "gated")) == "token_required"
    first = start(api).json()
    assert first["status"] == "queued" and first["resumed"] is False
    again = start(api)
    assert again.status_code == 409 and again.json()["error"]["details"]["download_id"] == first["download_id"]


def test_download_verifies_files_and_marks_the_model_ready(
    api: TestClient, settings: Settings, catalog: Path, provider: FakeProvider
) -> None:
    download_id = start(api).json()["download_id"]
    assert work(settings, provider, download_id) == "completed"
    card = item(api)
    assert card["state"] == "ready" and card["license_accepted_at"] and card["model_id"]
    folder = Path(api.get(f"{BASE}/models/{card['model_id']}").json()["path"])
    assert (folder / "model.onnx").read_bytes() == FILES["model.onnx"]
    assert json.loads((folder / "manifest.json").read_text())["catalog_id"] == "tiny"
    assert not (settings.effective_models_dir / ".partial" / "tiny").exists()
    assert code_of(start(api)) == "already_ready"
    events = api.get(f"{BASE}/downloads/{download_id}/events").text
    assert '"status": "completed"' in events and "event: progress" in events

    [installed] = api.get(f"{BASE}/models/installed").json()["items"]
    assert installed["origin"] == "catalog" and installed["catalog_id"] == "tiny"
    assert api.get(f"{BASE}/models/cache").json()["models"][0]["size_bytes"] > 0
    (folder / "extra.txt").write_bytes(b"MORE BYTES HERE")
    assert api.post(f"{BASE}/models/{card['model_id']}/verify", json={}).json()["state"] == "broken"
    assert start(api).status_code == 202  # a damaged model can be downloaded again
    assert work(settings, provider, api.get(f"{BASE}/downloads").json()["items"][0]["id"]) == "completed"
    assert item(api)["state"] == "ready"
    assert api.delete(f"{BASE}/models/{card['model_id']}").status_code == 204
    assert item(api)["state"] == "not_downloaded" and not folder.exists()


def test_pause_then_resume_continues_the_partial_file(
    api: TestClient, settings: Settings, catalog: Path, provider: FakeProvider
) -> None:
    download_id = start(api).json()["download_id"]
    provider.hook = lambda: api.post(f"{BASE}/downloads/{download_id}/pause")
    assert work(settings, provider, download_id) == "paused"
    card = item(api)
    assert card["state"] == "partial" and 0 < card["progress"]["bytes_done"] < card["progress"]["bytes_total"]
    assert code_of(api.post(f"{BASE}/downloads/{download_id}/pause")) == "not_running"
    provider.hook = None
    assert api.post(f"{BASE}/downloads/{download_id}/resume", json={}).status_code == 202
    assert work(settings, provider, download_id) == "completed"
    assert provider.starts[1] > 0  # the second fetch started where the first stopped


def test_cancel_deletes_partial_files(
    api: TestClient, settings: Settings, catalog: Path, provider: FakeProvider
) -> None:
    download_id = start(api).json()["download_id"]
    provider.hook = lambda: api.post(f"{BASE}/downloads/{download_id}/cancel", json={"delete_partial": True})
    assert work(settings, provider, download_id) == "cancelled"
    assert item(api)["state"] == "not_downloaded"
    assert not (settings.effective_models_dir / ".partial" / "tiny").exists()
    assert code_of(api.post(f"{BASE}/downloads/{download_id}/cancel")) == "not_running"


def test_network_errors_retry_then_pause_and_bad_bytes_fail(
    api: TestClient, settings: Settings, catalog: Path, provider: FakeProvider
) -> None:
    download_id = start(api).json()["download_id"]
    provider.network_failures = 2
    assert work(settings, provider, download_id) == "completed"
    api.delete(f"{BASE}/models/{item(api)['model_id']}")

    download_id = start(api).json()["download_id"]
    provider.network_failures = 99
    assert work(settings, provider, download_id) == "paused"
    assert api.get(f"{BASE}/downloads/{download_id}").json()["error_code"] == "network_error"
    provider.network_failures = 0
    api.post(f"{BASE}/downloads/{download_id}/cancel", json={"delete_partial": True})

    download_id = start(api).json()["download_id"]
    provider.corrupt = 5
    assert work(settings, provider, download_id) == "failed"
    assert api.get(f"{BASE}/downloads/{download_id}").json()["error_code"] == "checksum_mismatch"


def test_token_is_used_once_and_never_written_anywhere(
    api: TestClient, settings: Settings, catalog: Path, provider: FakeProvider, caplog: pytest.LogCaptureFixture
) -> None:
    provider.token_wanted = "a different token"
    download_id = start(api, "gated", token=TOKEN).json()["download_id"]
    taken = vault.take(download_id)[controller.TOKEN_KEY]
    assert taken == TOKEN and not vault.has(download_id)
    assert work(settings, provider, download_id, taken) == "failed"
    assert api.get(f"{BASE}/downloads/{download_id}").json()["error_code"] == "token_rejected"
    assert code_of(api.post(f"{BASE}/downloads/{download_id}/resume", json={})) == "token_required"

    provider.token_wanted = TOKEN
    api.post(f"{BASE}/downloads/{download_id}/resume", json={"token": TOKEN})
    assert work(settings, provider, download_id, vault.take(download_id)[controller.TOKEN_KEY]) == "completed"
    assert provider.seen_tokens[-1] == TOKEN

    assert TOKEN not in caplog.text
    for path in settings.home.rglob("*"):
        if path.is_file():
            assert TOKEN.encode() not in path.read_bytes(), path


def test_an_interrupted_token_download_asks_again_after_restart(
    api: TestClient, settings: Settings, catalog: Path
) -> None:
    download_id = start(api, "gated", token=TOKEN).json()["download_id"]
    vault.clear()
    engine = get_engine(settings)
    repository.claim_next(engine)
    assert repository.pause_orphans(engine) == [download_id]
    row = api.get(f"{BASE}/downloads/{download_id}").json()
    assert row["status"] == "paused" and row["error_code"] == "token_required"


def test_worker_runs_the_queue(api: TestClient, settings: Settings, catalog: Path) -> None:
    download_id = start(api).json()["download_id"]
    worker = DownloadWorker(settings)
    assert worker.run_once() is True  # the url provider refuses a non-HTTPS name, without touching the network
    assert api.get(f"{BASE}/downloads/{download_id}").json()["status"] == "failed"
    assert worker.run_once() is False


def test_stale_partials_are_cleaned(api: TestClient, settings: Settings, catalog: Path) -> None:
    from app.services.models.cache import installed

    stale = settings.effective_models_dir / ".partial" / "old-model" / "v1"
    stale.mkdir(parents=True)
    (stale / "f.part").write_bytes(b"12345")
    assert api.post(f"{BASE}/models/cache/clean-partials").json()["freed_bytes"] == 0
    assert installed.clean_partials(settings, get_engine(settings), older_than_s=0) == 5


def test_a_downloaded_model_runs_a_job_and_plan_warns_about_agpl(
    api: TestClient, settings: Settings, tmp_path: Path, local_hosts: None
) -> None:
    data = build_yolo_v8_onnx(tmp_path / "tiny.onnx").read_bytes()
    agpl = {"spdx": "AGPL-3.0-only", "url": "u", "note": "Share alike."}
    loader.set_catalog_path(write_catalog(tmp_path / "c.json", entry("real", {"model.onnx": data}, license=agpl)))
    try:
        import_id = create_import(settings, ["a.png"], size=(128, 64))
        definition = make_definition(detect={"model_ref": "catalog:real"}).model_dump(mode="json")
        request = {**definition, "source": {"import_id": import_id}}
        refused = api.post(f"{BASE}/jobs", json=request)
        assert refused.status_code == 409 and refused.json()["error"]["details"]["download_required"]

        download_id = start(api, "real").json()["download_id"]
        assert work(settings, FakeProvider({"model.onnx": data}, chunk=4096), download_id) == "completed"
        assert code_of(api.post(f"{BASE}/jobs", json=request)) == "runtime_missing"
        fake_runtime(settings)
        plan = api.post(f"{BASE}/jobs/plan", json=request).json()
        assert "agpl_model" in [w["code"] for w in plan["warnings"]]
        job_id = api.post(f"{BASE}/jobs", json=request).json()["job_id"]
        PipelineWorker(settings, worker_id="t", engine=get_engine(settings)).run_once()
        job = api.get(f"{BASE}/jobs/{job_id}").json()
        assert job["status"] == "completed", job["summary"]
        assert job["summary"]["classes"] == ["person", "stairs"]

        model_id = item(api, "real")["model_id"]
        tested = api.post(f"{BASE}/models/{model_id}/test", files={"file": ("x.png", _png())})
        assert tested.status_code == 200 and len(tested.json()["detections"]) == 2
    finally:
        loader.set_catalog_path(None)


def _png() -> bytes:
    import cv2
    import numpy as np

    return cv2.imencode(".png", np.zeros((64, 128, 3), np.uint8))[1].tobytes()
