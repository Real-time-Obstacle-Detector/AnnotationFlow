"""`privacy` stage: detect faces and licence plates and Gaussian-blur them.

Runs right after validation, before anything else touches the pixels (D39). OpenCV DNN
only (D37): YuNet through `cv2.FaceDetectorYN` and LPD-YuNet through `cv2.dnn`. Images with
nothing found are left untouched; the others are re-written to `work/01-privacy/`. Counts are
logged per image (`faces 2, plates 1 blurred`) and as a total at the end.
See docs: 08-privacy.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.core.errors import ApiError
from app.pipeline.errors import StageFailure
from app.pipeline.registry import register_stage
from app.pipeline.stage import JobContext, PlanContext, PlanWarning, Stage, StagePlan
from app.pipeline.workfiles import commit_file, params_hash, unique_path
from app.services.preprocess.privacy.engine.process import anonymise
from app.services.preprocess.privacy.engine.runtime import (
    DetectorSet,
    PrivacyModelMissingError,
    load_detectors,
    missing_targets,
)
from app.services.preprocess.privacy.schemas import PrivacyConfig
from app.shared.cvimage import ImageReadError, encode_like, load_bgr, write_bytes
from app.shared.types import Item


@register_stage
class PrivacyStage(Stage):
    """Blur faces and plates before anything else is done to the images."""

    name = "privacy"
    tag = "#privacy"
    Config = PrivacyConfig

    def plan(self, ctx: PlanContext, items_in: int) -> StagePlan:
        """Keep the count; refuse to plan when a needed model is not downloaded.

        Raises:
            ApiError: `409 privacy_model_missing` naming the first missing target.
        """
        assert isinstance(self.config, PrivacyConfig)
        problems = missing_targets(ctx.settings, list(self.config.targets))
        if problems:
            target, state = problems[0]
            raise ApiError(
                "privacy_model_missing",
                f"The {target} detector model is {state.replace('_', ' ')}. Download the privacy models first.",
                409,
                {"target": target, "state": state},
            )
        return StagePlan(
            items_out=items_in,
            est_seconds=0.15 * items_in * len(self.config.targets),
            est_disk_mb=0.4 * items_in,
            est_ram_mb=500,
            warnings=[
                PlanWarning(
                    code="privacy_limits",
                    message="Blurring reduces but does not guarantee anonymity; review before publishing.",
                )
            ],
        )

    def run(self, ctx: JobContext, items: list[Item]) -> list[Item]:
        """Detect and blur on every `ok` item."""
        assert isinstance(self.config, PrivacyConfig)
        config = self.config
        log = ctx.stage_logger(self.name)
        detectors = ctx.state.get("privacy_detectors")
        if not isinstance(detectors, DetectorSet):
            try:
                detectors = load_detectors(ctx.settings, list(config.targets), config.face, config.plate)
            except PrivacyModelMissingError as error:
                raise StageFailure("privacy_model_missing", str(error)) from error
        out_dir = ctx.work_dir("01-privacy")
        targets = [item for item in items if item.status == "ok"]
        faces_total = plates_total = images_changed = 0
        for index, item in enumerate(targets, start=1):
            ctx.check_cancelled()
            ctx.progress(self.name, index, len(targets))
            source = Path(item.path)
            try:
                image = load_bgr(source)
            except ImageReadError as error:
                item.status, item.reason = "failed", "unreadable"
                log.error(str(error), image=item.name, item_id=item.item_id, data={"event": "unreadable"})
                continue
            result = anonymise(image, detectors, config)
            for target, message in result.errors.items():
                log.warning(
                    f"{target} detector failed: {message}",
                    image=item.name,
                    item_id=item.item_id,
                    data={"event": "detector_failed", "target": target},
                )
            faces, plates = len(result.faces), len(result.plates)
            if config.save_masks:
                self._save_masks(ctx, item.name, result)
            if faces or plates:
                data, suffix = encode_like(result.image, source.suffix)
                destination = unique_path(out_dir, f"{Path(item.name).stem}{suffix}")
                write_bytes(destination, data)
                commit_file(ctx, item, destination, result.image.shape[1], result.image.shape[0])
                item.history.append(
                    {
                        "stage": self.name,
                        "op": "blur",
                        "faces": faces,
                        "plates": plates,
                        "params_hash": params_hash(config.model_dump(mode="json")),
                    }
                )
                images_changed += 1
            faces_total += faces
            plates_total += plates
            log.info(
                f"faces {faces}, plates {plates} blurred ({result.ms:.0f} ms)",
                image=item.name,
                item_id=item.item_id,
                data={"event": "blurred", "faces": faces, "plates": plates, "ms": round(result.ms, 1)},
            )
        ctx.state["privacy_totals"] = {"faces": faces_total, "plates": plates_total, "images": images_changed}
        log.info(
            f"Privacy: {faces_total} faces, {plates_total} plates blurred in {images_changed} images",
            data={"event": "privacy_done", "faces": faces_total, "plates": plates_total, "images": images_changed},
        )
        return items

    @staticmethod
    def _save_masks(ctx: JobContext, name: str, result: object) -> None:
        """Append the blurred boxes (no pixels) to `logs/privacy_boxes.jsonl` for audit."""
        faces = getattr(result, "faces", [])
        plates = getattr(result, "plates", [])
        row = {
            "image": name,
            "faces": [[round(v, 1) for v in r.box] for r in faces],
            "plates": [[round(v, 1) for v in r.box] for r in plates],
        }
        path = ctx.job_dir / "logs" / "privacy_boxes.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
