"""Synchronous helper with the v0.1 `process_image_paths` signature.

It runs the same stage graph as a queued job, in the calling process, without the
database. The guardrail batch scripts use it; the API does not.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.bootstrap import load_stages
from app.core.config import Settings
from app.core.logging import JobLogger
from app.pipeline.definition import JobDefinition, StageSpec
from app.pipeline.runner import dump_json, run_pipeline
from app.pipeline.stage import JobContext
from app.services.models.sources.roboflow.detector import ImageWorkflowClient, RoboflowDetector
from app.shared.types import Detector


@dataclass(frozen=True)
class PipelineConfig:
    """Settings that control dataset building for one job (v0.1 shape)."""

    train_ratio: float
    val_ratio: float
    test_ratio: float
    split_seed: int
    include_empty_labels: bool


def process_image_paths(
    image_paths: list[Path],
    job_dir: Path,
    roboflow_client: ImageWorkflowClient,
    config: PipelineConfig,
) -> dict[str, Any]:
    """Process images through cleanup, Roboflow inference and YOLO export in this process."""
    load_stages()
    definition = JobDefinition(
        stages=[
            StageSpec(name="validate"),
            StageSpec(name="detect", config={"include_empty": config.include_empty_labels}),
            StageSpec(
                name="split",
                config={
                    "train": config.train_ratio,
                    "val": config.val_ratio,
                    "test": config.test_ratio,
                    "seed": config.split_seed,
                },
            ),
            StageSpec(name="export"),
        ]
    )
    logger = JobLogger(job_dir.name, job_dir / "logs")

    def factory(_config: Any, _ctx: JobContext) -> Detector:
        return RoboflowDetector(roboflow_client)

    ctx = JobContext(
        job_id=job_dir.name,
        job_dir=job_dir,
        settings=Settings(_env_file=None),
        logger=logger,
        input_files=list(image_paths),
        detector_factory=factory,
    )
    try:
        summary = run_pipeline(definition, ctx).summary
    finally:
        logger.close()
    dump_json(job_dir / "summary.json", summary)
    return summary
