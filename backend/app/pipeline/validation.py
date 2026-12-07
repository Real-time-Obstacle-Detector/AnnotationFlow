"""Stage order rules (D39) and definition validation.

Fixed order: import, validate, privacy, enhance, compress, augment, detect, split,
export. `import`, `validate`, `detect`, `split` and `export` are mandatory; the
rest are optional and appear at most once. `import` is implied by `source` and is
added automatically. The graph is stored as a list so a future version can allow
reordering without a schema change.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ValidationError

from app.core.errors import ApiError
from app.pipeline.definition import JobDefinition, StageSpec
from app.pipeline.registry import get_stage, stage_names

STAGE_ORDER = ["import", "validate", "privacy", "enhance", "compress", "augment", "detect", "split", "export"]
MANDATORY = {"import", "validate", "detect", "split", "export"}


def with_implicit_import(stages: list[StageSpec], import_id: str | None = None) -> list[StageSpec]:
    """Return the stages with an `import` stage first (added from `source` when missing)."""
    if stages and stages[0].name == "import":
        return list(stages)
    return [StageSpec(name="import", config={"import_id": import_id}), *stages]


def validate_definition(definition: JobDefinition) -> list[StageSpec]:
    """Check stage names, order and mandatory stages.

    Returns:
        The normalised stage list including the implicit `import` stage.

    Raises:
        ApiError: `422 unknown_stage`, `422 invalid_stage_order` or `422 missing_stage`.
    """
    import_id = definition.source.import_id if definition.source else None
    stages = with_implicit_import(definition.stages, import_id)

    for spec in stages:
        if spec.name not in STAGE_ORDER or get_stage(spec.name) is None:
            raise ApiError(
                "unknown_stage",
                f"Stage '{spec.name}' is not available.",
                422,
                {"stage": spec.name, "available": stage_names()},
            )

    names = [spec.name for spec in stages]
    for name in names:
        if names.count(name) > 1:
            raise ApiError("invalid_stage_order", f"Stage '{name}' may appear only once.", 422, {"stage": name})
    positions = [STAGE_ORDER.index(name) for name in names]
    if positions != sorted(positions):
        raise ApiError(
            "invalid_stage_order",
            "Stages must follow the fixed order: " + " -> ".join(STAGE_ORDER) + ".",
            422,
            {"order": STAGE_ORDER, "given": names},
        )
    missing = [name for name in STAGE_ORDER if name in MANDATORY and name not in names]
    if missing:
        raise ApiError("missing_stage", f"Required stage(s) missing: {', '.join(missing)}.", 422, {"missing": missing})
    return stages


def parse_stage_config(spec: StageSpec) -> BaseModel:
    """Validate one stage's config against its pydantic schema.

    Raises:
        ApiError: `422 invalid_stage_config` with `details.fields`.
    """
    stage_cls = get_stage(spec.name)
    assert stage_cls is not None
    try:
        return stage_cls.Config.model_validate(spec.config)
    except ValidationError as error:
        fields: list[dict[str, Any]] = [
            {"field": ".".join(str(part) for part in item["loc"]), "message": item["msg"]} for item in error.errors()
        ]
        raise ApiError(
            "invalid_stage_config",
            f"Config of stage '{spec.name}' is not valid.",
            422,
            {"stage": spec.name, "fields": fields},
        ) from error
