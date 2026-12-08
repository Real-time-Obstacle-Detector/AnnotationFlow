"""Tests for settings defaults, env overrides and home resolution."""

from pathlib import Path

from app.core.config import Settings, default_home
from app.shared.splitting import split_grouped, split_items


def test_default_home_is_dot_annotationflow() -> None:
    """Without overrides the home is `~/.annotationflow`."""
    assert default_home(env={}, platform="darwin", user_home=Path("/home/u")) == Path("/home/u/.annotationflow")


def test_home_env_var_wins() -> None:
    """`ANNOTATIONFLOW_HOME` overrides every platform default."""
    env = {"ANNOTATIONFLOW_HOME": "/data/af", "LOCALAPPDATA": "C:/Users/u/AppData/Local"}
    assert default_home(env=env, platform="win32") == Path("/data/af")


def test_windows_uses_localappdata() -> None:
    """On Windows the home is under `%LOCALAPPDATA%`."""
    env = {"LOCALAPPDATA": "C:/Users/u/AppData/Local"}
    assert default_home(env=env, platform="win32") == Path("C:/Users/u/AppData/Local") / "AnnotationFlow"


def test_settings_defaults_and_derived_paths(tmp_path: Path) -> None:
    """Derived paths hang off the home and v0.1 defaults are kept."""
    settings = Settings(_env_file=None, annotationflow_home=tmp_path)  # type: ignore[call-arg]
    assert settings.db_path == tmp_path / "annotationflow.db"
    assert settings.jobs_dir == tmp_path / "jobs"
    assert settings.imports_dir == tmp_path / "imports"
    assert settings.effective_models_dir == tmp_path / "models"
    assert settings.max_pipeline_workers == 1
    assert (settings.train_ratio, settings.val_ratio, settings.test_ratio) == (0.8, 0.1, 0.1)
    assert settings.roboflow_confidence == 0.4


def test_settings_env_overrides(monkeypatch, tmp_path: Path) -> None:
    """Environment variables override defaults, including v0.1 keys."""
    monkeypatch.setenv("ROBOFLOW_CONFIDENCE", "0.7")
    monkeypatch.setenv("MAX_PIPELINE_WORKERS", "3")
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "m"))
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.roboflow_confidence == 0.7
    assert settings.max_pipeline_workers == 3
    assert settings.effective_models_dir == tmp_path / "m"


def test_grouped_split_matches_plain_split_for_singletons() -> None:
    """When every group has one member, grouping does not change the result."""
    items = list(range(11))
    plain = split_items(items, 0.8, 0.1, 0.1, seed=42)
    grouped = split_grouped(items, lambda value: value, 0.8, 0.1, 0.1, seed=42)
    assert plain == grouped


def test_grouped_split_keeps_groups_together() -> None:
    """Items of the same source never land in different splits."""
    items = [(source, variant) for source in range(10) for variant in ("a", "b", "c")]
    split = split_grouped(items, lambda item: item[0], 0.6, 0.2, 0.2, seed=1)
    homes: dict[int, set[str]] = {}
    for name in ("train", "valid", "test"):
        for source, _ in getattr(split, name):
            homes.setdefault(source, set()).add(name)
    assert all(len(places) == 1 for places in homes.values())
    assert sum(len(getattr(split, n)) for n in ("train", "valid", "test")) == 30
