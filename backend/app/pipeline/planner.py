"""Pre-run planning: validates a definition and sums the stage estimates (D11: warn only)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.core.config import Settings
from app.pipeline.definition import JobDefinition
from app.pipeline.registry import get_stage
from app.pipeline.stage import PlanContext, PlanWarning
from app.pipeline.validation import parse_stage_config, validate_definition


class StagePlanOut(BaseModel):
    """Per-stage line of the plan response."""

    name: str
    items_in: int
    items_out: int
    est_seconds: float = 0.0


class PlanResult(BaseModel):
    """Response of `POST /jobs/plan`."""

    valid: bool = True
    images_in: int
    stages: list[StagePlanOut]
    images_out: int
    est_seconds: float
    est_disk_mb: float
    est_ram_mb: float
    warnings: list[PlanWarning] = Field(default_factory=list)


def plan_definition(definition: JobDefinition, settings: Settings, images_in: int) -> PlanResult:
    """Validate `definition` and ask every stage to plan, without side effects.

    Raises:
        ApiError: For unknown stages, invalid order or invalid stage config.
    """
    specs = validate_definition(definition)
    ctx = PlanContext(settings=settings)
    lines: list[StagePlanOut] = []
    warnings: list[PlanWarning] = []
    seconds = disk = ram = 0.0
    count = images_in
    for spec in specs:
        stage_cls = get_stage(spec.name)
        assert stage_cls is not None
        stage = stage_cls(parse_stage_config(spec))
        plan = stage.plan(ctx, count)
        lines.append(
            StagePlanOut(name=spec.name, items_in=count, items_out=plan.items_out, est_seconds=plan.est_seconds)
        )
        warnings.extend(plan.warnings)
        seconds += plan.est_seconds
        disk += plan.est_disk_mb
        ram = max(ram, plan.est_ram_mb)
        count = plan.items_out
    return PlanResult(
        images_in=images_in,
        stages=lines,
        images_out=count,
        est_seconds=round(seconds, 1),
        est_disk_mb=round(disk, 1),
        est_ram_mb=round(ram, 1),
        warnings=warnings,
    )
