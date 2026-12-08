"""Augmentation routes (AG-05) and stage (AG-02, AG-03, AG-04)."""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.pipeline.definition import StageSpec
from app.pipeline.runner import run_pipeline
from app.pipeline.stages.split import SplitConfig, SplitStage
from app.services.preprocess.augment.schemas import AugmentConfig
from app.services.preprocess.augment.stage import AugmentStage
from app.shared.types import Detection, Item
from tests.support import create_import, file_ids, make_ctx, make_definition, synthetic_scene

BASE = "/api/v1/preprocess/augment"
THREE_OPS = [
    {"op": "flip", "params": {"axis": "horizontal"}},
    {"op": "noise", "params": {"kind": "gaussian", "sigma": 10}},
    {"op": "rotate", "params": {"angle": 180}},
]


def make_items(directory: Path, count: int, group: str | None = None) -> list[Item]:
    """JPEG items on disk, as the validate stage leaves them."""
    directory.mkdir(parents=True, exist_ok=True)
    items = []
    for number in range(count):
        path = directory / f"img{number}.jpg"
        cv2.imwrite(str(path), synthetic_scene(80, 60, seed=number))
        items.append(
            Item(
                item_id=f"itm{number}",
                source_id=f"itm{number}",
                group_id=group,
                name=path.name,
                path=str(path),
                width=80,
                height=60,
                bytes=path.stat().st_size,
            )
        )
    return items


def test_ten_images_three_ops_make_forty_items_with_documented_names(tmp_path: Path) -> None:
    """AG-02: originals stay, each op adds a full copy set, names and variants follow the docs."""
    items = make_items(tmp_path / "src", 10)
    ctx, _ = make_ctx(tmp_path, [])
    out = AugmentStage(AugmentConfig.model_validate({"seed": 7, "ops": THREE_OPS})).run(ctx, items)
    assert len(out) == 40 and [i.variant for i in out[:10]] == ["original"] * 10
    copies = out[10:]
    assert {i.variant for i in copies} == {"aug:flip_h", "aug:noise", "aug:rotate_180"}
    assert [i.name for i in copies[:1]] == ["img0__aug-flip-h.jpg"] and "img9__aug-rotate-180.jpg" in {
        i.name for i in copies
    }
    assert {i.source_id for i in copies} == {f"itm{n}" for n in range(10)}
    for op_set in (copies[:10], copies[10:20], copies[20:]):
        assert sorted(i.source_id for i in op_set) == sorted(f"itm{n}" for n in range(10))
    assert all(Path(i.path).is_file() and (i.width, i.height) == (80, 60) for i in copies)
    assert (ctx.job_dir / "work" / "04-augment" / "img3__aug-noise.jpg").is_file()


def test_every_image_gets_log_lines_and_rerun_reproduces_files(tmp_path: Path) -> None:
    """Same seed, same files byte for byte; a different seed changes the noise."""
    config = AugmentConfig.model_validate({"seed": 5, "ops": [{"op": "noise", "random": {"sigma": [5, 20]}}]})
    first = AugmentStage(config).run(make_ctx(tmp_path / "a", [])[0], make_items(tmp_path / "a" / "s", 3))
    ctx_b, _ = make_ctx(tmp_path / "b", [])
    second = AugmentStage(config).run(ctx_b, make_items(tmp_path / "b" / "s", 3))
    assert [Path(i.path).read_bytes() for i in first[3:]] == [Path(i.path).read_bytes() for i in second[3:]]
    log = (ctx_b.job_dir / "logs" / "augment.txt").read_text()
    assert all(f"img{n}.jpg" in log for n in range(3)) and "__aug-noise.jpg" in log
    other = AugmentStage(AugmentConfig.model_validate({"seed": 6, "ops": config.model_dump()["ops"]})).run(
        make_ctx(tmp_path / "c", [])[0], make_items(tmp_path / "c" / "s", 3)
    )
    assert Path(other[3].path).read_bytes() != Path(first[3].path).read_bytes()


def test_copies_inherit_group_and_boxes_are_transformed(tmp_path: Path) -> None:
    """A video group id is copied; an existing box follows the flip, and photometric ops keep it."""
    items = make_items(tmp_path / "src", 1, group="grp_video")
    items[0].detections = [Detection(class_name="x", class_id=0, score=0.9, x1=10, y1=5, x2=30, y2=25)]
    ctx, _ = make_ctx(tmp_path, [])
    config = AugmentConfig.model_validate({"ops": [{"op": "flip", "params": {"axis": "horizontal"}}, {"op": "gamma"}]})
    out = AugmentStage(config).run(ctx, items)
    flipped, gamma = out[1], out[2]
    assert flipped.group_id == gamma.group_id == "grp_video"
    assert (flipped.detections[0].x1, flipped.detections[0].x2) == (50.0, 70.0)
    assert (gamma.detections[0].x1, gamma.detections[0].x2) == (10.0, 30.0)
    assert out[0].detections[0].x1 == 10.0, "the original keeps its own box"


def test_split_keeps_each_source_and_its_copies_together(tmp_path: Path) -> None:
    """AG-03 property: across seeds and ratios no source_id spans two splits and the ratios hold within a group."""
    for seed in range(15):
        rng = random.Random(seed)
        count = rng.randint(5, 20)
        items = make_items(tmp_path / f"s{seed}", count)
        ctx, _ = make_ctx(tmp_path / f"c{seed}", [])
        out = AugmentStage(AugmentConfig.model_validate({"ops": THREE_OPS})).run(ctx, items)
        SplitStage(SplitConfig(train=0.7, val=0.2, test=0.1, seed=seed)).run(ctx, out)
        splits: dict[str, set[str | None]] = {}
        for item in out:
            splits.setdefault(item.source_id, set()).add(item.split)
        assert all(len(found) == 1 and None not in found for found in splits.values()), seed
        valid_groups = sum(1 for found in splits.values() if found == {"valid"})
        assert abs(valid_groups - round(count * 0.2)) <= 1, (seed, valid_groups, count)


def test_unreadable_original_is_failed_and_gets_no_copies(tmp_path: Path) -> None:
    """A corrupt file is marked failed; the others still get their copies."""
    items = make_items(tmp_path / "src", 2)
    Path(items[0].path).write_bytes(b"junk")
    out = AugmentStage(AugmentConfig.model_validate({"ops": [{"op": "gamma"}]})).run(make_ctx(tmp_path, [])[0], items)
    assert items[0].status == "failed" and len(out) == 3 and out[2].source_id == "itm1"


def test_augment_runs_after_compress_with_its_codec(tmp_path: Path) -> None:
    """Pipeline test: compress to WebP, then augment writes WebP copies and the dataset has 2x images."""
    source = tmp_path / "in"
    source.mkdir()
    for number in range(3):
        cv2.imwrite(str(source / f"p{number}.png"), synthetic_scene(120, 90, seed=number))
    ctx, _ = make_ctx(tmp_path, sorted(source.glob("*.png")))
    pre = [
        StageSpec(name="compress", config={"format": "webp", "webp": {"quality": 60}}),
        StageSpec(name="augment", config={"ops": [{"op": "flip"}]}),
    ]
    result = run_pipeline(make_definition(ratios=(0.5, 0.25, 0.25), pre=pre), ctx)
    assert result.summary["processed_images"] == 6
    names = sorted(p.name for p in (ctx.job_dir / "dataset").rglob("*.webp"))
    assert names == sorted([f"p{n}.webp" for n in range(3)] + [f"p{n}__aug-flip-h.webp" for n in range(3)])
    where = {i.name: i.split for i in result.items}
    assert all(where[f"p{n}.webp"] == where[f"p{n}__aug-flip-h.webp"] for n in range(3))


def test_list_and_preview_routes(api: TestClient, settings: Settings) -> None:
    """The listing has the nine ops with variants and hints; a seeded preview is reproducible."""
    items = {i["id"]: i for i in api.get(f"{BASE}/ops").json()["items"]}
    assert list(items) == [
        "flip",
        "rotate",
        "noise",
        "brightness_contrast",
        "gamma",
        "hsv_shift",
        "gaussian_blur",
        "motion_blur",
        "median_blur",
    ]
    assert items["rotate"]["variants"] == [90, 180, 270] and items["rotate"]["hint"] == "upright_models"
    assert items["flip"]["variant_hints"] == {"vertical": "upright_models"} and items["flip"]["geometric"] is True
    import_id = create_import(settings, [], arrays={"a.png": synthetic_scene()})
    image = {"import_id": import_id, "file_id": file_ids(api, import_id)["a.png"]}
    body = {"image": image, "random": {"sigma": [5, 15]}, "seed": 9}
    first = api.post(f"{BASE}/ops/noise/preview", json=body).json()
    second = api.post(f"{BASE}/ops/noise/preview", json=body).json()
    assert first["stats"]["sampled_params"] == second["stats"]["sampled_params"]
    assert 5 <= first["stats"]["sampled_params"]["sigma"] <= 15
    after = cv2.imdecode(np.frombuffer(api.get(first["after_url"]).content, np.uint8), cv2.IMREAD_COLOR)
    assert after.shape == (120, 160, 3)
    rotated = api.post(f"{BASE}/ops/rotate/preview", json={"image": image, "params": {"angle": 90}}).json()
    assert (rotated["stats"]["width"], rotated["stats"]["height"]) == (120, 160)


def test_preview_errors(api: TestClient, settings: Settings) -> None:
    """Unknown op, bad value, bad range and missing image answer with the documented codes."""
    import_id = create_import(settings, [], arrays={"a.png": synthetic_scene()})
    image = {"import_id": import_id, "file_id": file_ids(api, import_id)["a.png"]}
    assert api.post(f"{BASE}/ops/zoom/preview", json={"image": image}).json()["error"]["code"] == "op_not_found"
    bad = api.post(f"{BASE}/ops/gaussian_blur/preview", json={"image": image, "params": {"kernel": 4}})
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "params_invalid"
    backwards = api.post(f"{BASE}/ops/noise/preview", json={"image": image, "random": {"sigma": [20, 5]}})
    assert backwards.status_code == 422
    missing = api.post(f"{BASE}/ops/noise/preview", json={"image": {**image, "file_id": "f_x"}})
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "image_not_found"


def test_plan_route_and_job_plan_report_the_multiplied_count(api: TestClient, settings: Settings) -> None:
    """AG-04: 4 images with 3 ops predict 16 out, both from the augment route and from `/jobs/plan`, with warnings."""
    import_id = create_import(settings, ["a.png", "b.png", "c.png", "d.png"])
    ops = [{"op": "flip", "params": {"axis": "vertical"}}, {"op": "noise"}, {"op": "noise", "params": {"sigma": 30}}]
    plan = api.post(f"{BASE}/plan", json={"import_id": import_id, "ops": ops}).json()
    assert plan["images_in"] == 4 and plan["images_out"] == 16
    assert plan["per_op"] == {"flip-v": 4, "noise": 4, "noise-2": 4}
    assert any("upright" in w for w in plan["warnings"])
    assert api.post(f"{BASE}/plan", json={"import_id": "imp_zz", "ops": ops}).status_code == 404
    stages = [
        {"name": "validate", "config": {}},
        {"name": "augment", "config": {"ops": ops}},
        {"name": "detect", "config": {}},
        {"name": "split", "config": {}},
        {"name": "export", "config": {}},
    ]
    job_plan = api.post("/api/v1/jobs/plan", json={"source": {"import_id": import_id}, "stages": stages}).json()
    assert job_plan["images_out"] == 16
    codes = {w["code"] for w in job_plan["warnings"]}
    assert {"augment_multiplies", "augment_upright"} <= codes
