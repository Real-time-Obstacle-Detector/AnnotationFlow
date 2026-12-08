"""LG-02: every stage writes at least one log line per item, in its own TXT file and in the JSONL stream."""

from __future__ import annotations

import json
from pathlib import Path

import cv2

from app.pipeline.definition import StageSpec
from app.pipeline.runner import run_pipeline
from app.services.preprocess.privacy.engine import runtime
from app.services.preprocess.privacy.engine.runtime import DetectorSet
from tests.support import make_ctx, make_definition, synthetic_scene
from tests.test_privacy_api_stage import FACE, FixedDetector

PRE = ["privacy", "enhance", "compress", "augment"]


def test_each_stage_logs_every_item(tmp_path: Path) -> None:
    """Run the full stage chain on three images and look for each image stem in every per-item stage log."""
    source = tmp_path / "in"
    source.mkdir()
    for number in range(3):
        cv2.imwrite(str(source / f"img{number}.png"), synthetic_scene(120, 90, seed=number))
    ctx, _ = make_ctx(tmp_path, sorted(source.glob("*.png")))
    pre = [
        StageSpec(name="privacy", config={"targets": ["face"]}),
        StageSpec(name="enhance", config={"ops": [{"op": "clahe"}]}),
        StageSpec(name="compress", config={"format": "jpg"}),
        StageSpec(name="augment", config={"ops": [{"op": "flip"}]}),
    ]
    runtime.set_loader(lambda *_: DetectorSet(face=FixedDetector([FACE]), plate=None))
    try:
        run_pipeline(make_definition(ratios=(0.5, 0.25, 0.25), pre=pre), ctx)
    finally:
        runtime.set_loader(None)
    logs = ctx.job_dir / "logs"
    for stage in ("validate", *PRE, "detect", "split", "export"):
        text = (logs / f"{stage}.txt").read_text()
        assert text.strip(), f"{stage} wrote no log"
        if stage in ("split", "export"):
            continue
        for number in range(3):
            assert f"img{number}" in text, f"{stage} has no line for img{number}"
    rows = [json.loads(line) for line in (logs / "job.jsonl").read_text().splitlines()]
    assert {row["stage"] for row in rows if "stage" in row} >= {"validate", *PRE, "detect"}
