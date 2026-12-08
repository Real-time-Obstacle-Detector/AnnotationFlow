"""Enhancement routes (EN-04) and stage (EN-02)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.pipeline.definition import StageSpec
from app.pipeline.runner import run_pipeline
from app.shared.metrics import mean_l
from tests.support import create_import, file_ids, make_ctx, make_definition, synthetic_scene

BASE = "/api/v1/preprocess/enhance"


def image_of(api: TestClient, url: str) -> np.ndarray:
    """Fetch a preview image through the API and decode it."""
    response = api.get(url)
    assert response.status_code == 200 and response.headers["content-type"] == "image/webp"
    return cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)


def test_lists_all_ops_with_schemas(api: TestClient) -> None:
    """The listing has the seven ops in chain order, each with a JSON schema."""
    items = api.get(f"{BASE}/ops").json()["items"]
    assert [i["id"] for i in items] == [
        "white_balance",
        "gamma",
        "clahe",
        "denoise_nlm",
        "bilateral",
        "unsharp",
        "detail_enhance",
    ]
    clahe = next(i for i in items if i["id"] == "clahe")
    assert clahe["params_schema"]["properties"]["clip_limit"]["maximum"] == 8.0
    assert clahe["doc"] == "07-quality-enhancement/algorithms/clahe"


def test_op_preview_returns_urls_and_stats(api: TestClient, settings: Settings) -> None:
    """A gamma preview of a dark image brightens it and reports the numbers."""
    import_id = create_import(settings, [], arrays={"dark.png": synthetic_scene(dark=True)})
    file_id = file_ids(api, import_id)["dark.png"]
    response = api.post(
        f"{BASE}/ops/gamma/preview",
        json={"image": {"import_id": import_id, "file_id": file_id}, "params": {"gamma": 2.0}},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["stats"]["mean_l_after"] > body["stats"]["mean_l_before"]
    assert body["stats"]["psnr_db"] is not None and 0 < body["stats"]["ssim"] < 1
    before, after = image_of(api, body["before_url"]), image_of(api, body["after_url"])
    assert before.shape == after.shape == (120, 160, 3)
    assert mean_l(after) > mean_l(before)


def test_preview_errors(api: TestClient, settings: Settings) -> None:
    """Unknown op, bad params and a missing image answer with the documented codes."""
    import_id = create_import(settings, [], arrays={"a.png": synthetic_scene()})
    image = {"import_id": import_id, "file_id": file_ids(api, import_id)["a.png"]}
    assert api.post(f"{BASE}/ops/nope/preview", json={"image": image}).json()["error"]["code"] == "op_not_found"
    bad = api.post(f"{BASE}/ops/clahe/preview", json={"image": image, "params": {"clip_limit": 99}})
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "params_invalid"
    assert bad.json()["error"]["details"]["fields"][0]["field"] == "clip_limit"
    missing = api.post(f"{BASE}/ops/clahe/preview", json={"image": {"import_id": import_id, "file_id": "f_missing"}})
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "image_not_found"
    assert api.get("/api/v1/previews/pv_nothing/before.webp").json()["error"]["code"] == "preview_expired"


def test_chain_preview_lists_steps_and_honours_only_if_dark(api: TestClient, settings: Settings) -> None:
    """The chain reports each step; a bright image is skipped when `only_if_dark` is set."""
    import_id = create_import(
        settings, [], arrays={"dark.png": synthetic_scene(dark=True), "bright.png": synthetic_scene()}
    )
    ids = file_ids(api, import_id)
    config = {
        "ops": [{"op": "gamma", "params": {"gamma": 1.8}}, {"op": "unsharp"}],
        "auto": {"only_if_dark": True, "dark_threshold": 70},
    }
    dark = api.post(
        f"{BASE}/chain/preview", json={"image": {"import_id": import_id, "file_id": ids["dark.png"]}, "config": config}
    )
    assert [s["op"] for s in dark.json()["stats"]["steps"]] == ["gamma", "unsharp"]
    bright = api.post(
        f"{BASE}/chain/preview",
        json={"image": {"import_id": import_id, "file_id": ids["bright.png"]}, "config": config},
    )
    assert bright.json()["stats"]["skipped"] is True and bright.json()["stats"]["steps"] == []


def test_stage_enhances_dark_images_only_and_logs_each(tmp_path: Path) -> None:
    """EN-02 pipeline test: dark images are enhanced, bright ones skipped, every item gets a log line."""
    source = tmp_path / "in"
    source.mkdir()
    cv2.imwrite(str(source / "dark.png"), synthetic_scene(dark=True))
    cv2.imwrite(str(source / "bright.png"), synthetic_scene(seed=3))
    ctx, _ = make_ctx(tmp_path, [source / "dark.png", source / "bright.png"])
    enhance = StageSpec(
        name="enhance",
        config={
            "ops": [{"op": "gamma", "params": {"gamma": 2.0}}],
            "auto": {"only_if_dark": True, "dark_threshold": 70},
        },
    )
    result = run_pipeline(make_definition(pre=[enhance]), ctx)
    by_name = {item.name: item for item in result.items}
    assert any(h["stage"] == "enhance" for h in by_name["dark.jpg"].history)
    assert not any(h["stage"] == "enhance" for h in by_name["bright.jpg"].history)
    assert "02-enhance" in by_name["dark.jpg"].path
    log = (ctx.job_dir / "logs" / "enhance.txt").read_text()
    assert "dark.jpg" in log and "bright.jpg" in log and "skipped (mean L" in log
    assert not list((ctx.job_dir / "work" / "00-validate").glob("dark.jpg")), "the earlier intermediate is deleted"


def test_plan_warns_about_slow_denoise(api: TestClient, settings: Settings) -> None:
    """The plan keeps the count and warns that NLM is slow."""
    import_id = create_import(settings, ["a.png", "b.png"])
    body = {
        "source": {"import_id": import_id},
        "stages": [
            {"name": "validate", "config": {}},
            {"name": "enhance", "config": {"ops": [{"op": "denoise_nlm"}]}},
            {"name": "detect", "config": {}},
            {"name": "split", "config": {}},
            {"name": "export", "config": {}},
        ],
    }
    plan = api.post("/api/v1/jobs/plan", json=body).json()
    assert plan["images_out"] == 2
    assert any(w["code"] == "denoise_slow" for w in plan["warnings"])
    bad = {
        **body,
        "stages": [body["stages"][0], {"name": "enhance", "config": {"ops": [{"op": "nope"}]}}, *body["stages"][2:]],
    }
    assert api.post("/api/v1/jobs/plan", json=bad).json()["error"]["code"] == "invalid_stage_config"
