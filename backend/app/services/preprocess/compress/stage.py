"""`compress` stage: resize or letterbox, optional colour quantisation, then re-encode.

Order in the pipeline: after enhancement, before augmentation (D39). Each image goes
through `run_config` (resize/letterbox, quantise, codec) and is written to
`work/03-compress/`. When labels already exist on an item they are moved with the same
pixel map so they stay on the objects. The codec flags are stored in `ctx.state` so
the augment stage can write its copies the same way. See docs: 06-compression.
"""

from __future__ import annotations

import time
from pathlib import Path

from app.core.errors import ApiError
from app.pipeline.errors import StageFailure
from app.pipeline.registry import register_stage
from app.pipeline.stage import JobContext, PlanContext, PlanWarning, Stage, StagePlan
from app.pipeline.workfiles import commit_file, params_hash, unique_path
from app.services.preprocess.compress.engine.capabilities import avif_available
from app.services.preprocess.compress.engine.pipeline import EXTENSIONS, Outcome, codec_flags, run_config
from app.services.preprocess.compress.engine.types import AlgorithmUnavailableError
from app.services.preprocess.compress.schemas import CompressConfig
from app.shared.bbox import clip
from app.shared.cvimage import ImageReadError, decode, load_bgr, write_bytes
from app.shared.metrics import psnr, round_or_none
from app.shared.types import Item

SMALL_SIDE_WARNING = 640
MB = 1024 * 1024


def _megabytes(value: int | None) -> str:
    """Format a byte count as `1.23 MB`."""
    return f"{(value or 0) / MB:.2f} MB"


@register_stage
class CompressStage(Stage):
    """Make images lighter before annotation."""

    name = "compress"
    tag = "#compress"
    Config = CompressConfig

    def plan(self, ctx: PlanContext, items_in: int) -> StagePlan:
        """Warn about small sizes, lossy colour reduction and formats some trainers cannot read.

        Raises:
            ApiError: `409 algorithm_unavailable` when AVIF is chosen but this build cannot write it.
        """
        assert isinstance(self.config, CompressConfig)
        config = self.config
        warnings: list[PlanWarning] = []
        if config.format == "avif" and not avif_available():
            raise ApiError(
                "algorithm_unavailable",
                "AVIF is not available: this OpenCV build has no libavif.",
                409,
                {"algorithm": "avif", "reason": "opencv_built_without_avif"},
            )
        if config.resize and config.resize.mode == "max_side" and config.resize.max_side < SMALL_SIDE_WARNING:
            warnings.append(
                PlanWarning(
                    code="small_max_side",
                    message=f"A longest side below {SMALL_SIDE_WARNING} px hurts recall of small objects.",
                )
            )
        if config.quantize is not None and config.format in ("jpg", "webp", "avif"):
            warnings.append(
                PlanWarning(
                    code="quantize_lossy",
                    message="Colour quantisation with a lossy codec often grows the file and adds banding.",
                )
            )
        if config.format == "avif":
            warnings.append(PlanWarning(code="avif_trainers", message="Many training tools cannot read AVIF."))
        if config.format == "webp":
            warnings.append(PlanWarning(code="webp_trainers", message="Some trainers only read JPG and PNG."))
        if config.letterbox is not None:
            warnings.append(
                PlanWarning(code="letterbox_padding", message="Letterbox padding becomes part of the dataset images.")
            )
        seconds = {"jpg": 0.03, "webp": 0.05, "png": 0.15, "avif": 1.0}[config.format]
        return StagePlan(
            items_out=items_in,
            est_seconds=seconds * items_in,
            est_disk_mb=0.5 * items_in,
            est_ram_mb=300,
            warnings=warnings,
        )

    def run(self, ctx: JobContext, items: list[Item]) -> list[Item]:
        """Compress every `ok` item and log the size change."""
        assert isinstance(self.config, CompressConfig)
        config = self.config
        log = ctx.stage_logger(self.name)
        out_dir = ctx.work_dir("03-compress")
        targets = [item for item in items if item.status == "ok"]
        total_before = total_after = 0
        for index, item in enumerate(targets, start=1):
            ctx.check_cancelled()
            ctx.progress(self.name, index, len(targets))
            source = Path(item.path)
            try:
                image = load_bgr(source)
                started = time.perf_counter()
                outcome = run_config(image, config)
            except ImageReadError as error:
                item.status, item.reason = "failed", "unreadable"
                log.error(str(error), image=item.name, item_id=item.item_id, data={"event": "unreadable"})
                continue
            except AlgorithmUnavailableError as error:
                raise StageFailure("algorithm_unavailable", str(error)) from error
            ms = (time.perf_counter() - started) * 1000
            size_before = item.bytes or source.stat().st_size
            size_after = len(outcome.encoded)
            unchanged_pixels = outcome.geometry is None and not outcome.quantized
            if config.skip_if_larger and unchanged_pixels and size_after >= size_before:
                total_before += size_before
                total_after += size_before
                log.info(
                    f"kept original, re-encoding would grow it ({_megabytes(size_before)} to {_megabytes(size_after)})",
                    image=item.name,
                    item_id=item.item_id,
                    data={"event": "kept_original", "bytes_before": size_before, "bytes_after": size_after},
                )
                continue
            destination = unique_path(out_dir, f"{Path(item.name).stem}{outcome.ext}")
            write_bytes(destination, outcome.encoded)
            fidelity = self._fidelity(outcome)
            self._move_labels(item, outcome)
            commit_file(ctx, item, destination, outcome.image.shape[1], outcome.image.shape[0])
            item.history.append(self._history(config, outcome))
            total_before += size_before
            total_after += size_after
            saved = (1 - size_after / size_before) * 100 if size_before else 0.0
            quality = f" psnr {fidelity:.1f}" if fidelity is not None else ""
            log.info(
                f"{_megabytes(size_before)} to {_megabytes(size_after)} ({-saved:+.1f} %){quality} ({ms:.0f} ms)",
                image=item.name,
                item_id=item.item_id,
                data={
                    "event": "compressed",
                    "bytes_before": size_before,
                    "bytes_after": size_after,
                    "psnr_db": fidelity,
                    "format": config.format,
                    "width": item.width,
                    "height": item.height,
                },
            )
        ctx.state["output_codec"] = {"ext": EXTENSIONS[config.format], "params": codec_flags(config)}
        if total_before:
            log.info(
                f"compressed {len(targets)} images: {_megabytes(total_before)} to {_megabytes(total_after)}",
                data={"event": "compress_done", "bytes_before": total_before, "bytes_after": total_after},
            )
        return items

    @staticmethod
    def _fidelity(outcome: Outcome) -> float | None:
        """PSNR of the decoded file against the pixels that went into the codec."""
        try:
            return round_or_none(psnr(outcome.image, decode(outcome.encoded)), 1)
        except ImageReadError:
            return None

    @staticmethod
    def _move_labels(item: Item, outcome: Outcome) -> None:
        """Transform existing detections with the pixel map of the resize or letterbox."""
        geometry = outcome.geometry
        if geometry is None or not item.detections:
            return
        moved = []
        for detection in item.detections:
            box = clip(geometry.transform_box(detection.box), geometry.width, geometry.height)
            moved.append(detection.model_copy(update={"x1": box.x1, "y1": box.y1, "x2": box.x2, "y2": box.y2}))
        item.detections = moved

    @staticmethod
    def _history(config: CompressConfig, outcome: Outcome) -> dict[str, object]:
        """History entry; letterbox and resize record their scale and padding (docs: letterbox card)."""
        entry: dict[str, object] = {
            "stage": "compress",
            "op": "letterbox" if config.letterbox else "resize" if config.resize else "encode",
            "format": config.format,
            "params_hash": params_hash(config.model_dump(mode="json")),
        }
        if outcome.geometry is not None:
            entry["scale"] = [outcome.geometry.scale_x, outcome.geometry.scale_y]
            entry["pad"] = [outcome.geometry.pad_x, outcome.geometry.pad_y]
        return entry
