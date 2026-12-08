"""`enhance` stage: runs the configured chain of OpenCV enhancement ops on every image.

Order in the pipeline: after privacy, before compression (D39). Each image is read,
passed through the ops in order and written to `work/02-enhance/`; with
`auto.only_if_dark` bright images are left as they are. See docs: 07-quality-enhancement.
"""

from __future__ import annotations

import time
from pathlib import Path

from app.pipeline.registry import register_stage
from app.pipeline.stage import JobContext, PlanContext, PlanWarning, Stage, StagePlan
from app.pipeline.workfiles import commit_file, params_hash, unique_path
from app.services.preprocess.enhance.controller import run_chain
from app.services.preprocess.enhance.engine.registry import OPS
from app.services.preprocess.enhance.schemas import EnhanceConfig
from app.shared.cvimage import ImageReadError, encode_like, load_bgr, write_bytes
from app.shared.metrics import mean_l
from app.shared.types import Item

SECONDS_PER_IMAGE = {"very low": 0.005, "low": 0.02, "medium": 0.15, "high": 2.0}


@register_stage
class EnhanceStage(Stage):
    """Improve visibility of objects before annotation."""

    name = "enhance"
    tag = "#enhance"
    Config = EnhanceConfig

    def plan(self, ctx: PlanContext, items_in: int) -> StagePlan:
        """Cost is the sum of the op costs; denoising gets an explicit warning."""
        assert isinstance(self.config, EnhanceConfig)
        per_image = sum(SECONDS_PER_IMAGE.get(OPS[step.op].info.cost, 0.1) for step in self.config.ops)
        warnings = []
        if any(step.op == "denoise_nlm" for step in self.config.ops):
            warnings.append(
                PlanWarning(
                    code="denoise_slow", message=f"Denoising is slow: it adds about {per_image:.1f} s per image."
                )
            )
        return StagePlan(
            items_out=items_in,
            est_seconds=per_image * items_in,
            est_disk_mb=0.4 * items_in,
            est_ram_mb=400,
            warnings=warnings,
        )

    def run(self, ctx: JobContext, items: list[Item]) -> list[Item]:
        """Enhance every `ok` item and log what happened to its lightness."""
        assert isinstance(self.config, EnhanceConfig)
        config = self.config
        log = ctx.stage_logger(self.name)
        out_dir = ctx.work_dir("02-enhance")
        targets = [item for item in items if item.status == "ok"]
        chain = ", ".join(step.op for step in config.ops)
        for index, item in enumerate(targets, start=1):
            ctx.check_cancelled()
            ctx.progress(self.name, index, len(targets))
            try:
                image = load_bgr(Path(item.path))
            except ImageReadError as error:
                item.status, item.reason = "failed", "unreadable"
                log.error(str(error), image=item.name, item_id=item.item_id, data={"event": "unreadable"})
                continue
            before_l = mean_l(image)
            started = time.perf_counter()
            result, steps, skipped = run_chain(image, config)
            ms = (time.perf_counter() - started) * 1000
            if skipped:
                log.info(
                    f"skipped (mean L {before_l:.0f})",
                    image=item.name,
                    item_id=item.item_id,
                    data={"event": "skipped_bright", "mean_l": round(before_l, 1)},
                )
                continue
            data, suffix = encode_like(result, Path(item.path).suffix)
            destination = unique_path(out_dir, f"{Path(item.name).stem}{suffix}")
            write_bytes(destination, data)
            after_l = mean_l(result)
            commit_file(ctx, item, destination, result.shape[1], result.shape[0])
            for step in config.ops:
                item.history.append({"stage": self.name, "op": step.op, "params_hash": params_hash(step.params)})
            log.info(
                f"{chain}, mean L {before_l:.0f} to {after_l:.0f} ({ms:.0f} ms)",
                image=item.name,
                item_id=item.item_id,
                data={"event": "enhanced", "ops": [s.op for s in steps], "ms": round(ms, 1)},
            )
        return items
