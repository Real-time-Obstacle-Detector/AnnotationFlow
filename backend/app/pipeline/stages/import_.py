"""`import` stage: turns the job's input files into the initial working set.

Every import kind (upload, folder, archive, Google Drive, video) is already a list
of files, so this stage only reads `ctx.input_files` and copies the group ids of
video frames onto the items. See docs: 11-image-importing.
"""

from __future__ import annotations

from pydantic import BaseModel

from app.core.ids import new_id
from app.pipeline.registry import register_stage
from app.pipeline.stage import JobContext, PlanContext, Stage, StagePlan
from app.shared.types import Item


class ImportConfig(BaseModel):
    """Config of the import stage: which import to read (filled from `source.import_id`)."""

    import_id: str | None = None


@register_stage
class ImportStage(Stage):
    """Create one `Item` per input file."""

    name = "import"
    tag = "#import"
    Config = ImportConfig

    def plan(self, ctx: PlanContext, items_in: int) -> StagePlan:
        """Importing does not change the image count."""
        return StagePlan(items_out=items_in, est_seconds=0.001 * items_in)

    def run(self, ctx: JobContext, items: list[Item]) -> list[Item]:
        """Register every input file as an `ok` item and log it."""
        log = ctx.stage_logger(self.name)
        created: list[Item] = []
        total = len(ctx.input_files)
        for index, path in enumerate(ctx.input_files, start=1):
            ctx.check_cancelled()
            item_id = new_id("itm")
            size = path.stat().st_size if path.exists() else None
            created.append(
                Item(
                    item_id=item_id,
                    source_id=item_id,
                    group_id=ctx.input_groups.get(str(path)),
                    name=path.name,
                    path=str(path),
                    bytes=size,
                )
            )
            log.info(
                f"imported {path.name}", image=path.name, item_id=item_id, data={"event": "imported", "bytes": size}
            )
            ctx.progress(self.name, index, total)
        log.info(f"imported {total} images", data={"event": "import_done", "count": total})
        return created
