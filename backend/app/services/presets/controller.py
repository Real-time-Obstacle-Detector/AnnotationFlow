"""Use cases of the presets service (D8): create, read, replace, delete, export and import.

A preset is a stage list that can be applied to any import. It never contains
secrets or import ids: those are stripped before saving.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError
from sqlmodel import Session

from app.core.config import Settings
from app.core.db import get_engine, session_scope
from app.core.errors import ApiError
from app.core.ids import new_id
from app.core.timeutil import iso_z, utcnow
from app.pipeline.definition import JobDefinition, extract_secrets
from app.pipeline.validation import parse_stage_config, validate_definition
from app.services.presets import repository
from app.services.presets.models import Preset
from app.services.presets.schemas import PresetCreated, PresetIn, PresetList, PresetOut, PresetSummary


def _clean_definition(definition: dict[str, Any]) -> dict[str, Any]:
    """Validate a definition and return it without source or secrets.

    Raises:
        ApiError: `422 invalid_stage_order`, `unknown_stage`, `missing_stage` or `invalid_stage_config`.
    """
    clean, _ = extract_secrets(definition)
    clean.pop("source", None)
    parsed = JobDefinition.model_validate(clean)
    for spec in validate_definition(parsed):
        parse_stage_config(spec)
    for stage in clean.get("stages", []):
        # A run-time key marker is meaningless without a run: store the neutral "env" form.
        roboflow = stage.get("config", {}).get("roboflow")
        if isinstance(roboflow, dict) and "api_key" in roboflow:
            roboflow["api_key"] = "env"
    return clean


def _summary(preset: Preset) -> PresetSummary:
    """Convert a row to a list item."""
    return PresetSummary(
        id=preset.id,
        name=preset.name,
        description=preset.description,
        updated_at=iso_z(preset.updated_at) or "",
    )


def _out(preset: Preset) -> PresetOut:
    """Convert a row to the full API shape."""
    return PresetOut(
        **_summary(preset).model_dump(),
        definition=json.loads(preset.definition_json),
        created_at=iso_z(preset.created_at) or "",
    )


def _require(session: Session, preset_id: str) -> Preset:
    """Return the preset or raise `404 preset_not_found`."""
    preset = repository.get(session, preset_id)
    if preset is None:
        raise ApiError("preset_not_found", f"Preset '{preset_id}' was not found.", 404)
    return preset


def _ensure_name_free(session: Session, name: str, own_id: str | None = None) -> None:
    """Raise `409 preset_name_taken` if another preset uses the name."""
    other = repository.get_by_name(session, name)
    if other is not None and other.id != own_id:
        raise ApiError("preset_name_taken", f"A preset named '{name}' already exists.", 409)


def create(session: Session, body: PresetIn) -> PresetCreated:
    """`POST /presets`."""
    _ensure_name_free(session, body.name)
    definition = _clean_definition(body.definition.model_dump(mode="json"))
    preset = Preset(
        id=new_id("pre"), name=body.name, description=body.description, definition_json=json.dumps(definition)
    )
    repository.insert(session, preset)
    return PresetCreated(id=preset.id)


def list_presets(session: Session) -> PresetList:
    """`GET /presets` (all presets, ordered by name)."""
    rows, _ = repository.list_all(session, 1, 1000)
    return PresetList(items=[_summary(row) for row in rows])


def get(session: Session, preset_id: str) -> PresetOut:
    """`GET /presets/{id}`."""
    return _out(_require(session, preset_id))


def replace(session: Session, preset_id: str, body: PresetIn) -> PresetOut:
    """`PUT /presets/{id}`: full replace."""
    preset = _require(session, preset_id)
    _ensure_name_free(session, body.name, preset.id)
    preset.name, preset.description = body.name, body.description
    preset.definition_json = json.dumps(_clean_definition(body.definition.model_dump(mode="json")))
    preset.updated_at = utcnow()
    session.add(preset)
    session.flush()
    return _out(preset)


def delete(session: Session, preset_id: str) -> None:
    """`DELETE /presets/{id}`."""
    repository.delete(session, _require(session, preset_id))


def export(session: Session, preset_id: str) -> tuple[str, bytes]:
    """`GET /presets/{id}/export`: return `(filename, json_bytes)`."""
    preset = _require(session, preset_id)
    payload = {
        "name": preset.name,
        "description": preset.description,
        "definition": json.loads(preset.definition_json),
    }
    safe = "".join(char if char.isalnum() or char in "-_" else "-" for char in preset.name).strip("-") or "preset"
    return f"preset-{safe}.json", json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")


def import_preset(session: Session, raw: bytes) -> PresetCreated:
    """`POST /presets/import`: create a preset from an exported JSON file.

    Raises:
        ApiError: `422 preset_invalid` for unreadable or invalid files, `409 preset_name_taken`.
    """
    try:
        body = PresetIn.model_validate_json(raw)
        return create(session, body)
    except (ValidationError, ValueError) as error:
        raise ApiError(
            "preset_invalid", "The file is not a valid preset.", 422, {"reason": str(error)[:300]}
        ) from error
    except ApiError as error:
        if error.status_code == 422:
            raise ApiError("preset_invalid", error.message, 422, error.details) from error
        raise


class PresetsAdapter:
    """`PresetsPort` backed by the `presets` table."""

    def get_definition(self, settings: Settings, preset_id: str) -> dict[str, Any] | None:
        """Return the stored definition of a preset, or `None`."""
        with session_scope(get_engine(settings)) as session:
            preset = repository.get(session, preset_id)
            return json.loads(preset.definition_json) if preset else None
