"""`split` stage: assigns train/valid/test, keeping copies of one source and frames of one video together."""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, Field, model_validator

from app.pipeline.errors import StageFailure
from app.pipeline.registry import register_stage
from app.pipeline.stage import JobContext, PlanContext, Stage, StagePlan
from app.shared.splitting import split_grouped
from app.shared.types import Item


class SplitConfig(BaseModel):
    """Split ratios and seed. Ratios left empty fall back to `TRAIN_RATIO`, `VAL_RATIO`, `TEST_RATIO`."""

    train: float | None = Field(default=None, ge=0, le=1)
    val: float | None = Field(default=None, ge=0, le=1)
    test: float | None = Field(default=None, ge=0, le=1)
    seed: int | None = None
    group_by_source: bool = True

    @model_validator(mode="after")
    def _ratios_complete_and_sum_to_one(self) -> Self:
        """Either give all three ratios (summing to 1) or none."""
        given = [value is not None for value in (self.train, self.val, self.test)]
        if any(given) and not all(given):
            raise ValueError("train, val and test must be given together")
        if all(given) and abs((self.train or 0) + (self.val or 0) + (self.test or 0) - 1.0) > 1e-9:
            raise ValueError("train + val + test must equal 1.0")
        return self


def group_key(item: Item) -> str:
    """Return the split group of an item: its video group, else its source image (D32)."""
    return item.group_id or item.source_id


@register_stage
class SplitStage(Stage):
    """Assign every `ok` item to a split."""

    name = "split"
    tag = "#split"
    Config = SplitConfig

    def plan(self, ctx: PlanContext, items_in: int) -> StagePlan:
        """Splitting keeps the count."""
        return StagePlan(items_out=items_in, est_seconds=0.001 * items_in)

    def run(self, ctx: JobContext, items: list[Item]) -> list[Item]:
        """Split the `ok` items and log the counts and each assignment."""
        assert isinstance(self.config, SplitConfig)
        config, settings = self.config, ctx.settings
        ratios = (
            (config.train, config.val, config.test)
            if config.train is not None
            else (settings.train_ratio, settings.val_ratio, settings.test_ratio)
        )
        seed = config.seed if config.seed is not None else settings.split_seed
        log = ctx.stage_logger(self.name)
        ok_items = [item for item in items if item.status == "ok"]
        try:
            split = split_grouped(
                ok_items,
                group_key if config.group_by_source else (lambda item: item.item_id),
                ratios[0] or 0.0,
                ratios[1] or 0.0,
                ratios[2] or 0.0,
                seed,
            )
        except ValueError as error:
            raise StageFailure("invalid_split_ratios", str(error)) from error
        total = len(ok_items)
        done = 0
        for name, members in (("train", split.train), ("valid", split.valid), ("test", split.test)):
            for item in members:
                ctx.check_cancelled()
                item.split = name
                done += 1
                ctx.progress(self.name, done, total)
                log.info(
                    f"assigned to {name}", image=item.name, item_id=item.item_id, data={"event": "split", "split": name}
                )
        log.info(
            f"split {total} images: train {len(split.train)}, valid {len(split.valid)}, test {len(split.test)}",
            data={
                "event": "split_done",
                "seed": seed,
                "train": len(split.train),
                "valid": len(split.valid),
                "test": len(split.test),
            },
        )
        return items
