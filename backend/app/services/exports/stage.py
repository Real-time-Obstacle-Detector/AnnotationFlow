"""`export` stage: writes the dataset folder in the requested formats and, optionally, ZIPs.

Formats are YOLO, COCO JSON and Pascal VOC XML (D42). The stage can also draw the
detections on copies of the images and zip everything, together with the stats
files and the job logs. See docs: 13-dataset-output.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app import __version__
from app.pipeline.registry import register_stage
from app.pipeline.stage import JobContext, PlanContext, Stage, StagePlan
from app.services.exports.engine.dataset import ExportSettings, export_dataset
from app.services.exports.engine.readme import DatasetMeta
from app.shared.types import Item

Format = Literal["yolo", "coco", "voc"]


class ExportConfig(BaseModel):
    """Config of the export stage.

    Attributes:
        formats: One or more of `yolo`, `coco`, `voc`.
        visualize: Also write `visualized/` with boxes drawn (class colour, label, confidence).
        zip: Build `export/<job_id>-dataset.zip` (and `-visualized.zip`) at export time.
        coco_include_scores: Keep the detector confidence as `score` in COCO annotations.
        voc_one_based: Use the classic 1-based VOC pixel coordinates.
    """

    formats: list[Format] = Field(default=["yolo"], min_length=1)
    visualize: bool = False
    zip: bool = True
    coco_include_scores: bool = True
    voc_one_based: bool = True

    @field_validator("formats")
    @classmethod
    def _unique(cls, value: list[Format]) -> list[Format]:
        """Drop repeated formats while keeping the order."""
        return list(dict.fromkeys(value))


def settings_from(config: ExportConfig) -> ExportSettings:
    """Convert a stage config into engine settings."""
    return ExportSettings(
        formats=config.formats,
        visualize=config.visualize,
        make_zip=config.zip,
        coco_include_scores=config.coco_include_scores,
        voc_one_based=config.voc_one_based,
    )


def load_definition(ctx: JobContext) -> dict[str, Any]:
    """Read the job definition saved in `job.json` (empty when the file is missing)."""
    path = ctx.job_dir / "job.json"
    if not path.exists():
        return {}
    definition = json.loads(path.read_text(encoding="utf-8")).get("definition", {})
    return definition if isinstance(definition, dict) else {}


@register_stage
class ExportStage(Stage):
    """Write `dataset/` (and `visualized/`, ZIPs) from the split items."""

    name = "export"
    tag = "#export"
    Config = ExportConfig

    def plan(self, ctx: PlanContext, items_in: int) -> StagePlan:
        """Estimate disk use: the images once, plus drawn copies and ZIPs when requested."""
        assert isinstance(self.config, ExportConfig)
        copies = 1 + int(self.config.visualize) + int(self.config.zip) * (1 + int(self.config.visualize))
        return StagePlan(items_out=items_in, est_seconds=0.03 * items_in, est_disk_mb=0.5 * items_in * copies)

    def run(self, ctx: JobContext, items: list[Item]) -> list[Item]:
        """Write the dataset; failures on single images are logged and counted, not fatal."""
        assert isinstance(self.config, ExportConfig)
        meta = DatasetMeta(
            job_id=ctx.job_id,
            app_version=__version__,
            created=date.today().isoformat(),
            definition=load_definition(ctx),
            detector=ctx.state.get("detector"),
        )
        export_dataset(
            ctx.job_dir,
            items,
            list(ctx.state.get("classes") or []),
            settings_from(self.config),
            meta,
            ctx.stage_logger(self.name),
            timings=ctx.state.get("timings"),
            progress=lambda done, total: ctx.progress(self.name, done, total),
            check_cancelled=ctx.check_cancelled,
        )
        return items
