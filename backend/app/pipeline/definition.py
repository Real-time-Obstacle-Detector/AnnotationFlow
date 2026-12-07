"""Job definition models and secret extraction.

A definition is the JSON saved with a job and used as the preset format:
`{version, name?, source?, stages: [{name, config}]}`. It never contains secrets;
`extract_secrets()` moves them out before anything is stored. See docs:
01-system-design/02-stage-graph section 5 and 02-roboflow-workflow.
"""

from __future__ import annotations

import copy
from typing import Any

from pydantic import BaseModel, Field


class StageSpec(BaseModel):
    """One stage entry of a definition."""

    name: str
    config: dict[str, Any] = Field(default_factory=dict)


class SourceRef(BaseModel):
    """Where the job's images come from."""

    import_id: str | None = None


class JobDefinition(BaseModel):
    """A complete, serialisable job description."""

    version: int = 1
    name: str | None = None
    source: SourceRef | None = None
    stages: list[StageSpec] = Field(default_factory=list)


ROBOFLOW_KEY = "roboflow_api_key"


def extract_secrets(
    definition: dict[str, Any], top_level_roboflow: dict[str, Any] | None = None
) -> tuple[dict[str, Any], dict[str, str]]:
    """Split run-time secrets from a raw definition.

    The detect stage may carry `roboflow.api_key` (and the request may carry a
    top-level `roboflow` block). A real key is moved into the returned secrets and
    the stored definition says `"runtime"`; a missing key is stored as `"env"`.

    Args:
        definition: Raw definition dict (not modified).
        top_level_roboflow: The optional `roboflow` block next to the definition in `POST /jobs`.

    Returns:
        `(clean_definition, secrets)`.
    """
    clean = copy.deepcopy(definition)
    secrets: dict[str, str] = {}
    for stage in clean.get("stages", []):
        if stage.get("name") != "detect":
            continue
        config = stage.setdefault("config", {})
        block = dict(config.get("roboflow") or {})
        for key, value in (top_level_roboflow or {}).items():
            block.setdefault(key, value)
        if block or str(config.get("model_ref", "roboflow:default")).startswith("roboflow:"):
            key_value = block.get("api_key")
            if key_value and key_value not in ("env", "runtime"):
                secrets[ROBOFLOW_KEY] = str(key_value)
                block["api_key"] = "runtime"
            elif key_value != "runtime":
                block["api_key"] = "env"
            config["roboflow"] = block
    return clean, secrets
