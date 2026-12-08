"""The pip requirements used without uv must cover every runtime dependency of the project."""

from __future__ import annotations

import tomllib
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]


def test_requirements_txt_covers_the_project_dependencies() -> None:
    project = tomllib.loads((BACKEND / "pyproject.toml").read_text())["project"]
    lines = (BACKEND / "requirements.txt").read_text().splitlines()
    listed = {line.strip() for line in lines if line.strip() and not line.startswith("#")}
    assert set(project["dependencies"]) <= listed, set(project["dependencies"]) - listed
