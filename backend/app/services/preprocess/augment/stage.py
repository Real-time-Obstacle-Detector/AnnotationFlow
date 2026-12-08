"""`augment` stage: each op entry makes one separate full copy set of every image (D31).

Order in the pipeline: after compression, before detection (D39), so copies inherit
blurred faces and compression and are annotated by the detector like any image. A copy
keeps the `source_id` and `group_id` of its original, so the split stage puts an original
and all its copies in the same split (D32). If an item already carries boxes they are
transformed for flip and rotate. Copies are named `<stem>__aug-<label>.<ext>`.
See docs: 09-augmentation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from app.core.ids import new_id
from app.pipeline.registry import register_stage
from app.pipeline.stage import JobContext, PlanContext, PlanWarning, Stage, StagePlan
from app.pipeline.workfiles import params_hash, unique_path
from app.services.preprocess.augment.controller import UPRIGHT_HINT
from app.services.preprocess.augment.engine.registry import OPS, copy_labels, sample_params
from app.services.preprocess.augment.engine.seeds import rng_for
from app.services.preprocess.augment.schemas import AugmentConfig
from app.shared.cvimage import ImageReadError, encode, encode_like, load_bgr, write_bytes
from app.shared.types import BBox, Item


def encode_copy(image: np.ndarray, suffix: str, codec: dict[str, Any] | None) -> tuple[bytes, str]:
    """Encode a copy with the compress stage's flags when the format matches, else at archive quality."""
    if codec and codec.get("ext") == suffix.lower():
        return encode(image, suffix.lower(), list(codec["params"])), suffix.lower()
    return encode_like(image, suffix)


@register_stage
class AugmentStage(Stage):
    """Create extra copies with one transformation each."""

    name = "augment"
    tag = "#augment"
    Config = AugmentConfig

    def plan(self, ctx: PlanContext, items_in: int) -> StagePlan:
        """`items_out = items_in x (1 + ops)`, with the multiplication and upright warnings."""
        assert isinstance(self.config, AugmentConfig)
        ops = self.config.ops
        factor = 1 + len(ops)
        warnings = [
            PlanWarning(
                code="augment_multiplies",
                message=f"Augmentation multiplies images by {factor}: {items_in} in, {items_in * factor} out. "
                "Detection time grows the same way.",
            )
        ]
        if any(
            (entry.op == "flip" and entry.params.get("axis") == "vertical")
            or (entry.op == "rotate" and entry.params.get("angle", 90) in (90, 270))
            for entry in ops
        ):
            warnings.append(PlanWarning(code="augment_upright", message=UPRIGHT_HINT))
        copies = items_in * len(ops)
        return StagePlan(
            items_out=items_in * factor,
            est_seconds=0.05 * copies,
            est_disk_mb=0.6 * copies,
            est_ram_mb=300,
            warnings=warnings,
        )

    def run(self, ctx: JobContext, items: list[Item]) -> list[Item]:
        """Make one copy per (image, op entry) and return originals followed by each copy set."""
        assert isinstance(self.config, AugmentConfig)
        config = self.config
        log = ctx.stage_logger(self.name)
        out_dir = ctx.work_dir("04-augment")
        codec = ctx.state.get("output_codec")
        originals = [item for item in items if item.status == "ok"]
        labels = copy_labels([(entry.op, entry.params) for entry in config.ops])
        sets: list[list[Item]] = [[] for _ in config.ops]
        total = len(originals)
        for index, source in enumerate(originals, start=1):
            ctx.check_cancelled()
            ctx.progress(self.name, index, total)
            try:
                image = load_bgr(Path(source.path))
            except ImageReadError as error:
                source.status, source.reason = "failed", "unreadable"
                log.error(str(error), image=source.name, item_id=source.item_id, data={"event": "unreadable"})
                continue
            for position, (entry, label) in enumerate(zip(config.ops, labels, strict=True)):
                op = OPS[entry.op]
                rng = rng_for(config.seed, source.name, f"{position}:{entry.op}")
                params = sample_params(op, entry.params, entry.random, rng)
                result = op.apply(image, params, rng)
                data, suffix = encode_copy(result, Path(source.path).suffix, codec)
                name = f"{Path(source.name).stem}__aug-{label}{suffix}"
                destination = unique_path(out_dir, name)
                write_bytes(destination, data)
                copy = Item(
                    item_id=new_id("itm"),
                    source_id=source.source_id,
                    group_id=source.group_id,
                    variant=f"aug:{label.replace('-', '_')}",
                    name=destination.name,
                    path=str(destination),
                    width=result.shape[1],
                    height=result.shape[0],
                    bytes=len(data),
                    detections=self._move_boxes(source, op, params, image.shape[1], image.shape[0]),
                    history=[
                        *source.history,
                        {
                            "stage": self.name,
                            "op": entry.op,
                            "variant": label,
                            "params_hash": params_hash(params.model_dump()),
                            "seed": config.seed,
                        },
                    ],
                )
                sets[position].append(copy)
                shown = ", ".join(f"{key} {value}" for key, value in params.model_dump().items())
                log.info(
                    f"{source.name} to {destination.name} ({shown})",
                    image=source.name,
                    item_id=source.item_id,
                    data={
                        "event": "augmented",
                        "op": entry.op,
                        "copy": destination.name,
                        "params": params.model_dump(),
                    },
                )
        copies = [copy for group in sets for copy in group]
        log.info(
            f"made {len(copies)} copies of {len(originals)} images with {len(config.ops)} ops",
            data={"event": "augment_done", "copies": len(copies), "originals": len(originals)},
        )
        return [*items, *copies]

    @staticmethod
    def _move_boxes(source: Item, op: Any, params: Any, width: int, height: int) -> list[Any]:
        """Return the source's boxes after a flip or rotation (photometric ops keep them)."""
        moved = []
        for detection in source.detections:
            box = op.transform_box(detection.box, params, width, height) if op.geometric else detection.box
            box = BBox(*box)
            moved.append(detection.model_copy(update={"x1": box.x1, "y1": box.y1, "x2": box.x2, "y2": box.y2}))
        return moved
