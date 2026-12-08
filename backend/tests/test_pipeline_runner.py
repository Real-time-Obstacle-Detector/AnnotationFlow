"""Pipeline runner tests: the v0.1 flow reproduced on the stage graph with a fake detector."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.core.errors import ApiError
from app.pipeline.definition import JobDefinition, StageSpec
from app.pipeline.errors import JobCancelled
from app.pipeline.runner import run_pipeline
from tests.support import FakeClient, bus_result, make_ctx, make_definition, make_images

LABEL = "0 0.500000 0.500000 0.200000 0.200000\n"
EMPTY = [{"predictions": {"image": {"width": 100, "height": 50}, "predictions": []}}]


def test_builds_yolo_dataset_with_remapped_classes(tmp_path: Path) -> None:
    """Normalise, detect, split and export produce the v0.1 dataset byte for byte."""
    images = make_images(tmp_path / "in", ["bus.png"])
    ctx, _ = make_ctx(tmp_path, images)
    result = run_pipeline(make_definition(), ctx)

    dataset = ctx.job_dir / "dataset"
    assert result.summary["processed_images"] == 1
    assert result.summary["classes"] == ["bus"]
    assert (dataset / "train" / "images" / "bus.jpg").exists()
    assert (dataset / "train" / "labels" / "bus.txt").read_text(encoding="utf-8") == LABEL
    assert (dataset / "data.yaml").read_text(encoding="utf-8").endswith("nc: 1\nnames: ['bus']\n")


def test_exact_duplicates_are_marked_and_skipped(tmp_path: Path) -> None:
    """Two files with identical bytes produce one dataset image and one duplicate."""
    first = make_images(tmp_path / "in", ["a.png"])[0]
    copy = tmp_path / "in" / "b.png"
    copy.write_bytes(first.read_bytes())
    ctx, _ = make_ctx(tmp_path, [first, copy])
    result = run_pipeline(make_definition(), ctx)
    assert result.summary["duplicate_images"] == 1
    assert result.summary["processed_images"] == 1
    assert [item.reason for item in result.items if item.status == "duplicate"] == ["exact_duplicate"]


class FlakyClient(FakeClient):
    """Raises for one file name."""

    def run_image(self, image_path: Path) -> Any:
        """Fail for `fail.jpg`."""
        if image_path.name == "fail.jpg":
            raise RuntimeError("Roboflow 502 Bad Gateway")
        return super().run_image(image_path)


def test_continues_after_workflow_error_and_logs_it(tmp_path: Path) -> None:
    """One detector failure marks that item failed, keeps the rest and writes raw error rows."""
    images = make_images(tmp_path / "in", ["ok.png", "fail.png"])
    ctx, _ = make_ctx(tmp_path, images, client=FlakyClient())
    result = run_pipeline(make_definition(), ctx)
    assert result.summary["processed_images"] == 1
    assert result.summary["failed_images"] == 1
    assert (ctx.job_dir / "dataset" / "train" / "labels" / "ok.txt").read_text(encoding="utf-8") == LABEL
    assert not (ctx.job_dir / "dataset" / "train" / "labels" / "fail.txt").exists()
    assert "Roboflow 502 Bad Gateway" in (ctx.job_dir / "detect" / "raw.jsonl").read_text(encoding="utf-8")
    assert "predict failed: Roboflow 502 Bad Gateway" in (ctx.job_dir / "logs" / "detect.txt").read_text()


def test_null_image_metadata_falls_back_to_real_size(tmp_path: Path) -> None:
    """Null width/height in the response use the normalised image size."""
    response = bus_result(0, 0)
    response[0]["detections"]["image"] = {"width": None, "height": None}
    ctx, _ = make_ctx(tmp_path, make_images(tmp_path / "in", ["bus.png"]), client=FakeClient(response))
    run_pipeline(make_definition(), ctx)
    assert (ctx.job_dir / "dataset" / "train" / "labels" / "bus.txt").read_text(encoding="utf-8") == LABEL


def test_images_without_detections_are_skipped_and_yaml_has_object(tmp_path: Path) -> None:
    """No detections means `skipped`, not `failed`; data.yaml falls back to one `object` class."""
    ctx, _ = make_ctx(tmp_path, make_images(tmp_path / "in", ["empty.png"]), client=FakeClient(EMPTY))
    result = run_pipeline(make_definition(), ctx)
    assert (result.summary["processed_images"], result.summary["failed_images"], result.summary["skipped_images"]) == (
        0,
        0,
        1,
    )
    assert (ctx.job_dir / "dataset" / "data.yaml").read_text(encoding="utf-8") == (
        "path: .\ntrain: train/images\nval: valid/images\ntest: test/images\n\nnc: 1\nnames: ['object']\n"
    )


def test_predictions_key_is_accepted(tmp_path: Path) -> None:
    """The real find-bus workflow answers under `predictions`."""
    ctx, _ = make_ctx(
        tmp_path, make_images(tmp_path / "in", ["bus.png"]), client=FakeClient(bus_result(key="predictions"))
    )
    assert run_pipeline(make_definition(), ctx).summary["classes"] == ["bus"]


def test_scales_boxes_when_reported_size_differs(tmp_path: Path) -> None:
    """A response measured on a half-size image is scaled back, giving the same normalised label."""
    response = [
        {
            "predictions": {
                "image": {"width": 50, "height": 25},
                "predictions": [{"class": "bus", "x": 25, "y": 12.5, "width": 10, "height": 5}],
            }
        }
    ]
    ctx, _ = make_ctx(tmp_path, make_images(tmp_path / "in", ["bus.png"]), client=FakeClient(response))
    run_pipeline(make_definition(), ctx)
    assert (ctx.job_dir / "dataset" / "train" / "labels" / "bus.txt").read_text(encoding="utf-8") == LABEL


def test_unsupported_and_corrupt_files_fail_per_item(tmp_path: Path) -> None:
    """An unsupported extension or corrupt image no longer aborts the whole job."""
    good = make_images(tmp_path / "in", ["good.png"])[0]
    text = tmp_path / "in" / "notes.txt"
    text.write_text("hello")
    corrupt = tmp_path / "in" / "broken.png"
    corrupt.write_bytes(b"not an image")
    ctx, _ = make_ctx(tmp_path, [good, text, corrupt])
    result = run_pipeline(make_definition(), ctx)
    assert result.summary["processed_images"] == 1
    assert {item.name: item.reason for item in result.items if item.status == "failed"} == {
        "notes.txt": "unsupported_type",
        "broken.png": "unreadable",
    }


def test_split_counts_and_grouping(tmp_path: Path) -> None:
    """Counts follow the ratios and `items.jsonl` mirrors the working set."""
    images = make_images(tmp_path / "in", [f"img{i}.png" for i in range(10)])
    ctx, _ = make_ctx(tmp_path, images)
    result = run_pipeline(make_definition(ratios=(0.8, 0.1, 0.1)), ctx)
    assert (result.summary["train_count"], result.summary["valid_count"], result.summary["test_count"]) == (8, 1, 1)
    rows = [json.loads(line) for line in (ctx.job_dir / "items.jsonl").read_text().splitlines()]
    assert len(rows) == 10 and {row["split"] for row in rows} == {"train", "valid", "test"}


def test_every_stage_logs_a_line_per_image_and_emits_events(tmp_path: Path) -> None:
    """LG-02: each active stage writes at least one tagged line per item; stage events are emitted."""
    images = make_images(tmp_path / "in", ["a.png", "b.png", "c.png"])
    ctx, emitter = make_ctx(tmp_path, images)
    run_pipeline(make_definition(ratios=(0.6, 0.2, 0.2)), ctx)
    records = [json.loads(line) for line in (ctx.job_dir / "logs" / "job.jsonl").read_text().splitlines()]
    for tag in ("#import", "#validate", "#detect", "#split", "#export"):
        for name in ("a.jpg", "b.jpg", "c.jpg") if tag != "#import" else ("a.png", "b.png", "c.png"):
            assert any(r["tag"] == tag and r["image"] == name for r in records), (tag, name)
    types = [event for event, _ in emitter.events]
    assert types.count("stage_started") == 5 and types.count("stage_finished") == 5
    assert any(event == "progress" for event in types)


def test_cancellation_stops_the_run(tmp_path: Path) -> None:
    """`check_cancelled` raises `JobCancelled` between items."""
    ctx, _ = make_ctx(tmp_path, make_images(tmp_path / "in", ["a.png", "b.png", "c.png"]), cancel_after=4)
    with pytest.raises(JobCancelled):
        run_pipeline(make_definition(), ctx)


@pytest.mark.parametrize(
    ("stages", "code"),
    [
        (["validate", "split", "detect", "export"], "invalid_stage_order"),
        (["validate", "detect", "detect", "split", "export"], "invalid_stage_order"),
        (["validate", "detect", "split"], "missing_stage"),
        (["validate", "teleport", "detect", "split", "export"], "unknown_stage"),
        (["validate", "nope", "detect", "split", "export"], "unknown_stage"),
    ],
)
def test_order_rules(stages: list[str], code: str) -> None:
    """The fixed order (D39) is enforced with the documented error codes."""
    from app.pipeline.validation import validate_definition

    definition = JobDefinition(stages=[StageSpec(name=name) for name in stages])
    with pytest.raises(ApiError) as caught:
        validate_definition(definition)
    assert caught.value.code == code and caught.value.status_code == 422


def test_import_stage_is_implicit() -> None:
    """`import` is added in front when the definition only lists the other stages."""
    from app.pipeline.validation import validate_definition

    assert [spec.name for spec in validate_definition(make_definition())] == [
        "import",
        "validate",
        "detect",
        "split",
        "export",
    ]
