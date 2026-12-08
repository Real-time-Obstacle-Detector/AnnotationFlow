"""Secret vault, internal take-once endpoint and the import service."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.core.secrets import SecretVault, take_job_secrets, vault
from app.main import app
from app.services.imports import service


def test_vault_is_take_once_and_expires() -> None:
    """Secrets are removed on read and unavailable after the TTL."""
    box = SecretVault()
    box.put("job_1", {"roboflow_api_key": "k"}, ttl_s=60)
    assert box.has("job_1")
    assert box.take("job_1") == {"roboflow_api_key": "k"}
    assert box.take("job_1") == {}
    box.put("job_2", {"a": "b"}, ttl_s=-1)
    assert box.take("job_2") == {}


def test_broker_reads_the_in_process_vault_without_internal_url(settings: Settings) -> None:
    """With no internal API URL the broker takes from the vault directly."""
    vault.clear()
    vault.put("job_9", {"roboflow_api_key": "abc"}, 60)
    assert take_job_secrets(settings, "job_9") == {"roboflow_api_key": "abc"}
    assert take_job_secrets(settings, "job_9") == {}


def test_internal_endpoint_needs_the_boot_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the shared secret the route looks like it does not exist; with it, secrets are handed out once."""
    monkeypatch.setenv("INTERNAL_SECRET", "per-boot-secret")
    get_settings.cache_clear()
    vault.clear()
    vault.put("job_5", {"roboflow_api_key": "abc"}, 60)
    client = TestClient(app)
    assert client.post("/internal/secrets/job_5/take").status_code == 404
    assert client.post("/internal/secrets/job_5/take", headers={"X-Internal-Secret": "wrong"}).status_code == 404
    ok = client.post("/internal/secrets/job_5/take", headers={"X-Internal-Secret": "per-boot-secret"})
    assert ok.json() == {"secrets": {"roboflow_api_key": "abc"}}
    again = client.post("/internal/secrets/job_5/take", headers={"X-Internal-Secret": "per-boot-secret"})
    assert again.json() == {"secrets": {}}


def test_internal_endpoint_is_disabled_without_a_secret() -> None:
    """With `INTERNAL_SECRET` unset the endpoint always answers 404."""
    assert TestClient(app).post("/internal/secrets/job_5/take", headers={"X-Internal-Secret": ""}).status_code == 404


def test_store_files_keeps_order_and_avoids_overwrites(tmp_path: Path) -> None:
    """Uploads keep their order, path tricks are flattened and clashing names get a suffix."""
    names, total, skipped = service.store_files(
        tmp_path / "imp",
        [
            ("b.png", io.BytesIO(b"1")),
            ("../evil/a.png", io.BytesIO(b"22")),
            ("b.png", io.BytesIO(b"333")),
            (None, io.BytesIO(b"")),
        ],
    )
    assert names == ["b.png", "a.png", "b_2.png", "upload"] and total == 6 and skipped == []
    assert [path.name for path in service.list_import_files(tmp_path / "imp")] == names
    assert not (tmp_path / "evil").exists()
