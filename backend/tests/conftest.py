"""Shared fixtures: every test gets an isolated app home and a fresh settings cache."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Point `ANNOTATIONFLOW_HOME` at a temp folder so tests never touch `~/.annotationflow`."""
    home = tmp_path / "af-home"
    monkeypatch.setenv("ANNOTATIONFLOW_HOME", str(home))
    get_settings.cache_clear()
    yield home
    get_settings.cache_clear()


@pytest.fixture
def settings(isolated_home: Path) -> Settings:
    """Settings that ignore `.env` files and use the isolated home."""
    return Settings(_env_file=None, annotationflow_home=isolated_home, roboflow_api_key="env-key")  # type: ignore[call-arg]


@pytest.fixture
def api(settings: Settings) -> Iterator[TestClient]:
    """A client for `/api/v1` with the guard header preset and the settings overridden to the temp home."""
    from app.core.secrets import vault
    from app.main import app

    vault.clear()
    app.dependency_overrides[get_settings] = lambda: settings
    client = TestClient(app, headers={"X-AnnotationFlow": "1"})
    try:
        yield client
    finally:
        app.dependency_overrides.clear()
