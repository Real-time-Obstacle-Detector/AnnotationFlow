"""`export` stage: writes the YOLO dataset (images, labels, `data.yaml`) from the split items.

COCO, Pascal VOC, drawn-box images and ZIP output are Phase 1; the config only
accepts what is implemented so the API never silently ignores an option.
See docs: 13-dataset-output.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from app.pipeline.registry import register_stage
from app.pipeline.stage import JobContext, PlanContext, Stage, StagePlan
from app.services.exports.engine.yolo import ensure_yolo_split_dirs, write_data_yaml, write_detection_label_file
from app.shared.imageio import image_size
from app.shared.types import Item


class ExportConfig(BaseModel):
    """Config of the export stage (Phase 0: YOLO only)."""

    formats: list[Literal["yolo"]] = ["yolo"]
    visualize: Literal[False] = False
    zip: Literal[False] = False


@register_stage
class ExportStage(Stage):
    """Write `dataset/` in the YOLO layout."""

    name = "export"
    tag = "#export"
    Config = ExportConfig

    def plan(self, ctx: PlanContext, items_in: int) -> StagePlan:
        """Export copies each image once."""
        return StagePlan(items_out=items_in, est_seconds=0.02 * items_in, est_disk_mb=0.5 * items_in)

    def run(self, ctx: JobContext, items: list[Item]) -> list[Item]:
        """Copy images and write one label file per `ok` item, then `data.yaml`."""
        log = ctx.stage_logger(self.name)
        dataset_dir = ctx.job_dir / "dataset"
        ensure_yolo_split_dirs(dataset_dir)
        exportable = [item for item in items if item.status == "ok" and item.split]
        for index, item in enumerate(exportable, start=1):
            ctx.check_cancelled()
            assert item.split is not None
            source = Path(item.path)
            width, height = (item.width, item.height) if item.width and item.height else image_size(source)
            shutil.copy2(source, dataset_dir / item.split / "images" / source.name)
            write_detection_label_file(
                dataset_dir / item.split / "labels" / f"{source.stem}.txt", item.detections, width, height
            )
            log.info(
                f"wrote {len(item.detections)} labels to {item.split}",
                image=item.name,
                item_id=item.item_id,
                data={"event": "labels_written", "split": item.split, "boxes": len(item.detections)},
            )
            ctx.progress(self.name, index, len(exportable))
        classes = list(ctx.state.get("classes") or []) or ["object"]
        write_data_yaml(dataset_dir, classes)
        log.info(
            f"wrote YOLO dataset with {len(exportable)} images and {len(classes)} classes",
            data={"event": "export_done", "images": len(exportable), "classes": classes},
        )
        return items
