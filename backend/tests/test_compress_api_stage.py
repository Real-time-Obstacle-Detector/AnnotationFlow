"""Compression routes (CP-05) and stage (CP-04)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.pipeline.definition import StageSpec
from app.pipeline.runner import run_pipeline
from app.pipeline.stage import JobContext
from app.services.preprocess.compress.engine import capabilities
from app.services.preprocess.compress.schemas import CompressConfig
from app.services.preprocess.compress.stage import CompressStage
from app.shared.types import Detection, Item
from tests.support import create_import, file_ids, make_ctx, make_definition
from tests.test_compress_engine import photo

BASE = "/api/v1/preprocess/compress"


def ref(api: TestClient, settings: Settings, image: np.ndarray, name: str = "a.png") -> dict[str, str]:
    """Create an import with one image and return the `image` body."""
    import_id = create_import(settings, [], arrays={name: image})
    return {"import_id": import_id, "file_id": file_ids(api, import_id)[name]}


def test_listing_shows_availability_and_schemas(api: TestClient) -> None:
    """All eight algorithms are listed; AVIF's availability follows the build probe."""
    items = {i["id"]: i for i in api.get(f"{BASE}/algorithms").json()["items"]}
    assert list(items) == [
        "resize",
        "letterbox",
        "jpeg",
        "webp",
        "avif",
        "png",
        "chroma_subsampling",
        "color_quantization",
    ]
    assert (
        items["resize"]["available"] is True
        and items["resize"]["params_schema"]["properties"]["max_side"]["minimum"] == 64
    )
    assert items["avif"]["available"] == capabilities.avif_available()
    if not items["avif"]["available"]:
        assert items["avif"]["reason"] == "opencv_built_without_avif"
    assert items["png"]["lossy"] is False and items["jpeg"]["lossy"] is True


def test_resize_preview_reports_sizes_and_approximate_psnr(api: TestClient, settings: Settings) -> None:
    """Halving the size gives fewer pixels, real encoded bytes and an approximate PSNR."""
    image = ref(api, settings, photo(640, 480))
    body = api.post(f"{BASE}/algorithms/resize/preview", json={"image": image, "params": {"max_side": 320}}).json()
    stats = body["stats"]
    assert (stats["width_before"], stats["height_before"], stats["width_after"], stats["height_after"]) == (
        640,
        480,
        320,
        240,
    )
    assert stats["bytes_after"] > 0 and stats["ratio"] == pytest.approx(
        stats["bytes_after"] / stats["bytes_before"], abs=1e-3
    )
    assert stats["psnr_approx"] is True and stats["psnr_db"] is not None and 0 < stats["ssim"] < 1
    assert api.get(body["after_url"]).status_code == 200


def test_codec_preview_uses_real_encoded_bytes(api: TestClient, settings: Settings) -> None:
    """A low-quality JPEG preview is smaller than a high-quality one and PSNR drops."""
    image = ref(api, settings, photo())
    high = api.post(f"{BASE}/algorithms/jpeg/preview", json={"image": image, "params": {"quality": 95}}).json()["stats"]
    low = api.post(f"{BASE}/algorithms/jpeg/preview", json={"image": image, "params": {"quality": 20}}).json()["stats"]
    assert low["bytes_after"] < high["bytes_after"] and low["psnr_db"] < high["psnr_db"] and low["encoded_as"] == "jpg"
    assert low["psnr_approx"] is False


def test_preview_errors(api: TestClient, settings: Settings) -> None:
    """Unknown algorithm, invalid params and missing image use the documented codes."""
    image = ref(api, settings, photo())
    assert (
        api.post(f"{BASE}/algorithms/zip/preview", json={"image": image}).json()["error"]["code"]
        == "algorithm_not_found"
    )
    bad = api.post(f"{BASE}/algorithms/jpeg/preview", json={"image": image, "params": {"quality": 400}})
    assert bad.status_code == 422 and bad.json()["error"]["details"]["fields"][0]["field"] == "quality"
    missing = api.post(f"{BASE}/algorithms/jpeg/preview", json={"image": {**image, "file_id": "f_none"}})
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "image_not_found"


def test_unavailable_avif_answers_409_instead_of_crashing(
    api: TestClient, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CP-05: with no libavif the preview, the chain and the plan all answer 409 `algorithm_unavailable`."""
    monkeypatch.setattr(capabilities, "avif_available", lambda: False)
    monkeypatch.setattr("app.services.preprocess.compress.engine.avif.avif_available", lambda: False)
    monkeypatch.setattr("app.services.preprocess.compress.stage.avif_available", lambda: False)
    image = ref(api, settings, photo())
    listed = {i["id"]: i for i in api.get(f"{BASE}/algorithms").json()["items"]}
    assert listed["avif"]["available"] is False and listed["avif"]["reason"] == "opencv_built_without_avif"
    one = api.post(f"{BASE}/algorithms/avif/preview", json={"image": image})
    assert one.status_code == 409 and one.json()["error"]["code"] == "algorithm_unavailable"
    chain = api.post(f"{BASE}/chain/preview", json={"image": image, "config": {"format": "avif"}})
    assert chain.status_code == 409
    plan_body = {
        "source": {"import_id": image["import_id"]},
        "stages": [
            {"name": "validate", "config": {}},
            {"name": "compress", "config": {"format": "avif"}},
            {"name": "detect", "config": {}},
            {"name": "split", "config": {}},
            {"name": "export", "config": {}},
        ],
    }
    assert api.post("/api/v1/jobs/plan", json=plan_body).json()["error"]["code"] == "algorithm_unavailable"


def test_chain_preview_lists_bytes_after_each_step(api: TestClient, settings: Settings) -> None:
    """Resize then quantise then WebP gives three steps with shrinking pixel counts."""
    image = ref(api, settings, photo(640, 480))
    config: dict[str, Any] = {
        "resize": {"max_side": 320},
        "quantize": {"k": 16},
        "format": "webp",
        "webp": {"quality": 70},
    }
    stats = api.post(f"{BASE}/chain/preview", json={"image": image, "config": config}).json()["stats"]
    assert [s["step"] for s in stats["steps"]] == ["resize", "color_quantization", "webp"]
    assert stats["steps"][0]["width"] == 320 and stats["encoded_as"] == "webp"
    both = api.post(f"{BASE}/chain/preview", json={"image": image, "config": {"resize": {}, "letterbox": {}}})
    assert both.status_code == 422


def make_item(path: Path, name: str, detections: list[Detection] | None = None) -> Item:
    """A JPEG item as the validate stage would have produced it."""
    return Item(
        item_id=name,
        source_id=name,
        name=name,
        path=str(path),
        bytes=path.stat().st_size,
        detections=detections or [],
    )


def stage_ctx(tmp_path: Path) -> JobContext:
    """A job context with no input files."""
    ctx, _ = make_ctx(tmp_path, [])
    return ctx


def test_stage_resizes_files_logs_sizes_and_moves_existing_labels(tmp_path: Path) -> None:
    """CP-04: the file shrinks, the history records scale and padding, and a label moves with the exact numbers."""
    source = tmp_path / "in" / "a.jpg"
    source.parent.mkdir()
    cv2.imwrite(str(source), photo(640, 480))
    label = Detection(class_name="x", class_id=0, score=0.9, x1=100, y1=50, x2=300, y2=250)
    item = make_item(source, "a.jpg", [label])
    ctx = stage_ctx(tmp_path)
    config = CompressConfig.model_validate({"letterbox": {"size": 320}, "format": "jpg", "jpeg": {"quality": 70}})
    CompressStage(config).run(ctx, [item])
    assert (item.width, item.height) == (320, 320) and "03-compress" in item.path
    # scale 0.5, top padding (320 - 240) / 2 = 40
    moved = item.detections[0]
    assert (moved.x1, moved.y1, moved.x2, moved.y2) == (50.0, 65.0, 150.0, 165.0)
    entry = item.history[-1]
    assert entry["op"] == "letterbox" and entry["scale"] == [0.5, 0.5] and entry["pad"] == [0.0, 40.0]
    assert "MB to" in (ctx.job_dir / "logs" / "compress.txt").read_text()
    assert ctx.state["output_codec"]["ext"] == ".jpg"


def test_skip_if_larger_keeps_the_original_file(tmp_path: Path) -> None:
    """Re-encoding a small JPEG photo as PNG would grow it, so the input file stays."""
    source = tmp_path / "in" / "a.jpg"
    source.parent.mkdir()
    cv2.imwrite(str(source), photo(), [cv2.IMWRITE_JPEG_QUALITY, 60])
    item = make_item(source, "a.jpg")
    ctx = stage_ctx(tmp_path)
    CompressStage(CompressConfig.model_validate({"format": "png"})).run(ctx, [item])
    assert item.path == str(source) and item.name == "a.jpg"
    assert "kept original" in (ctx.job_dir / "logs" / "compress.txt").read_text()
    forced = make_item(source, "a.jpg")
    CompressStage(CompressConfig.model_validate({"format": "png", "skip_if_larger": False})).run(ctx, [forced])
    assert forced.name == "a.png"


def test_unreadable_image_fails_only_that_item(tmp_path: Path) -> None:
    """A corrupt file is marked failed and the rest continue."""
    good, bad = tmp_path / "in" / "g.jpg", tmp_path / "in" / "b.jpg"
    good.parent.mkdir()
    cv2.imwrite(str(good), photo())
    bad.write_bytes(b"junk")
    items = [make_item(bad, "b.jpg"), make_item(good, "g.jpg")]
    CompressStage(CompressConfig.model_validate({"resize": {"max_side": 160}})).run(stage_ctx(tmp_path), items)
    assert (items[0].status, items[0].reason) == ("failed", "unreadable") and items[1].width == 160


def test_pipeline_with_compress_changes_extension_and_exports_it(tmp_path: Path) -> None:
    """CP-04 pipeline: WebP output reaches the dataset folder with its new extension."""
    source = tmp_path / "in"
    source.mkdir()
    cv2.imwrite(str(source / "a.png"), photo(400, 300))
    ctx, _ = make_ctx(tmp_path, [source / "a.png"])
    compress = StageSpec(name="compress", config={"resize": {"max_side": 200}, "format": "webp"})
    result = run_pipeline(make_definition(pre=[compress]), ctx)
    assert result.summary["processed_images"] == 1
    assert (ctx.job_dir / "dataset" / "train" / "images" / "a.webp").exists()


def test_plan_warnings(api: TestClient, settings: Settings) -> None:
    """Small max side, letterbox, quantise-with-JPEG and WebP each add a warning."""
    import_id = create_import(settings, ["a.png"])
    stages = [
        {"name": "validate", "config": {}},
        {"name": "compress", "config": {"resize": {"max_side": 512}, "quantize": {}, "format": "webp"}},
        {"name": "detect", "config": {}},
        {"name": "split", "config": {}},
        {"name": "export", "config": {}},
    ]
    plan = api.post("/api/v1/jobs/plan", json={"source": {"import_id": import_id}, "stages": stages}).json()
    codes = {w["code"] for w in plan["warnings"]}
    assert {"small_max_side", "quantize_lossy", "webp_trainers"} <= codes
