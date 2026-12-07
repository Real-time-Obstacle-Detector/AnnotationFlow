"""`validate` stage: exact-duplicate removal, JPG normalisation and size checks.

Wraps the v0.1 behaviour: sha256 of the original bytes decides duplicates, every
other image is converted to an upright RGB JPG inside the job's work folder.
Unreadable or unsupported files are marked `failed` instead of aborting the job.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from app.core.logging import StageLogger
from app.pipeline.registry import register_stage
from app.pipeline.stage import JobContext, PlanContext, PlanWarning, Stage, StagePlan
from app.shared.hashing import file_sha256
from app.shared.imageio import UnsupportedImageFormatError, image_size, normalize_to_jpg
from app.shared.types import Item


class ValidateConfig(BaseModel):
    """Config of the validate stage."""

    normalize_to: Literal["jpg"] = "jpg"
    dedupe: Literal["sha256", "none"] = "sha256"
    min_side_px: int = Field(default=0, ge=0)


def unique_path(directory: Path, name: str) -> Path:
    """Return `directory/name`, adding `_2`, `_3`, ... when the file already exists."""
    candidate = directory / name
    stem, suffix = Path(name).stem, Path(name).suffix
    counter = 2
    while candidate.exists():
        candidate = directory / f"{stem}_{counter}{suffix}"
        counter += 1
    return candidate


@register_stage
class ValidateStage(Stage):
    """Deduplicate and normalise images."""

    name = "validate"
    tag = "#validate"
    Config = ValidateConfig

    def plan(self, ctx: PlanContext, items_in: int) -> StagePlan:
        """Duplicates are only known at run time, so the plan keeps the count."""
        return StagePlan(
            items_out=items_in,
            est_seconds=0.05 * items_in,
            est_disk_mb=0.5 * items_in,
            est_ram_mb=200,
            warnings=[PlanWarning(code="dedupe_unknown", message="Exact duplicates are removed while running.")]
            if self.config_dedupe() and items_in > 1
            else [],
        )

    def config_dedupe(self) -> bool:
        """Return whether duplicate detection is enabled."""
        assert isinstance(self.config, ValidateConfig)
        return self.config.dedupe == "sha256"

    def run(self, ctx: JobContext, items: list[Item]) -> list[Item]:
        """Mark duplicates, normalise the rest and record sizes."""
        assert isinstance(self.config, ValidateConfig)
        log = ctx.stage_logger(self.name)
        out_dir = ctx.work_dir("00-validate")
        seen: dict[str, str] = {}
        total = len(items)
        for index, item in enumerate(items, start=1):
            ctx.check_cancelled()
            ctx.progress(self.name, index, total)
            if item.status != "ok":
                continue
            source = Path(item.path)
            try:
                digest = file_sha256(source)
            except OSError as error:
                self._fail(item, "unreadable", f"could not read file: {error}", log)
                continue
            item.sha256 = digest
            if self.config.dedupe == "sha256" and digest in seen:
                item.status, item.reason = "duplicate", "exact_duplicate"
                log.warning(
                    f"skipped exact duplicate of {seen[digest]}",
                    image=item.name,
                    item_id=item.item_id,
                    data={"event": "duplicate", "duplicate_of": seen[digest]},
                )
                continue
            destination = unique_path(out_dir, f"{source.stem}.jpg")
            try:
                normalize_to_jpg(source, destination)
                width, height = image_size(destination)
            except UnsupportedImageFormatError as error:
                self._fail(item, "unsupported_type", str(error), log)
                continue
            except Exception as error:  # Pillow raises many types for corrupt files.
                self._fail(item, "unreadable", f"could not decode image: {error}", log)
                continue
            if self.config.min_side_px and min(width, height) < self.config.min_side_px:
                item.status, item.reason = "skipped", "too_small"
                log.warning(f"skipped, side below {self.config.min_side_px} px ({width}x{height})", image=item.name)
                continue
            seen[digest] = destination.name
            original_name = item.name
            item.path, item.name = str(destination), destination.name
            item.width, item.height = width, height
            item.bytes = destination.stat().st_size
            item.history.append({"stage": self.name, "op": "normalize_jpg"})
            log.info(
                f"normalized {original_name} to JPG ({width}x{height})",
                image=item.name,
                item_id=item.item_id,
                data={"event": "normalized", "width": width, "height": height, "bytes": item.bytes},
            )
        return items

    @staticmethod
    def _fail(item: Item, reason: str, message: str, log: StageLogger) -> None:
        """Mark an item failed and log why."""
        item.status, item.reason = "failed", reason
        log.error(message, image=item.name, item_id=item.item_id, data={"event": "invalid", "reason": reason})
