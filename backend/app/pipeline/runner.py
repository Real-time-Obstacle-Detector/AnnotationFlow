"""Runs a job definition: instantiates the stages, runs them in order and emits events.

The runner owns the working set between stages, persists it as `items.jsonl`
after every stage, and builds the job summary. Individual image failures are
recorded on items by the stages; only stage-level failures raise.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.pipeline.definition import JobDefinition
from app.pipeline.registry import get_stage
from app.pipeline.stage import JobContext, count_ok
from app.pipeline.validation import parse_stage_config, validate_definition
from app.shared.types import Item


@dataclass
class RunResult:
    """Outcome of a finished run."""

    items: list[Item]
    classes: list[str]
    timings: dict[str, float] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)


def write_items(path: Path, items: list[Item]) -> None:
    """Write the working set to `items.jsonl` atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".jsonl.tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(item.model_dump_json() + "\n")
    os.replace(temp, path)


def summarize(items: list[Item], classes: list[str], timings: dict[str, float], dataset_dir: Path) -> dict[str, Any]:
    """Build the job summary (v0.1 keys plus timings) from the final working set."""

    def count(status: str) -> int:
        return sum(1 for item in items if item.status == status)

    return {
        "input_images": len(items),
        "processed_images": count_ok(items),
        "duplicate_images": count("duplicate"),
        "failed_images": count("failed"),
        "skipped_images": count("skipped"),
        "classes": classes or ["object"],
        "train_count": sum(1 for item in items if item.status == "ok" and item.split == "train"),
        "valid_count": sum(1 for item in items if item.status == "ok" and item.split == "valid"),
        "test_count": sum(1 for item in items if item.status == "ok" and item.split == "test"),
        "dataset_dir": str(dataset_dir),
        "timings_s": {name: round(seconds, 3) for name, seconds in timings.items()},
    }


def run_pipeline(definition: JobDefinition, ctx: JobContext) -> RunResult:
    """Run every stage of `definition` in order.

    Raises:
        ApiError: If the definition is invalid.
        JobCancelled: If cancellation was requested between items or stages.
        StageFailure: If a stage cannot continue.
    """
    specs = validate_definition(definition)
    stages = []
    for spec in specs:
        stage_cls = get_stage(spec.name)
        assert stage_cls is not None
        stages.append(stage_cls(parse_stage_config(spec)))

    items: list[Item] = []
    timings: dict[str, float] = {}
    ctx.state["timings"] = timings  # read by the export stage for `stats/summary.json`
    for stage in stages:
        ctx.check_cancelled()
        items_in = count_ok(items) if items else len(ctx.input_files)
        if ctx.emitter is not None:
            ctx.emitter.emit("stage_started", {"stage": stage.name, "items_in": items_in})
        started = time.monotonic()
        items = stage.run(ctx, items)
        seconds = time.monotonic() - started
        timings[stage.name] = seconds
        items_out = count_ok(items)
        if ctx.emitter is not None:
            ctx.emitter.emit(
                "stage_finished",
                {"stage": stage.name, "items_in": items_in, "items_out": items_out, "seconds": round(seconds, 3)},
            )
        ctx.logger.info("#job", f"stage {stage.name} finished: {items_out} of {len(items)} images ok", stage="job")
        write_items(ctx.job_dir / "items.jsonl", items)

    classes = list(ctx.state.get("classes", []))
    summary = summarize(items, classes, timings, ctx.job_dir / "dataset")
    return RunResult(items=items, classes=classes, timings=timings, summary=summary)


def dump_json(path: Path, payload: Any) -> None:
    """Write pretty JSON with sorted keys (used for `summary.json` and `job.json`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
