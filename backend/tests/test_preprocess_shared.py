"""Shared pre-processing plumbing: metrics (EN-03, CP-03), preview store and image helpers."""

from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.core.config import Settings
from app.core.errors import ApiError
from app.core.preprocess import PreviewStore
from app.shared import metrics
from app.shared.cvimage import ImageReadError, fit_max_side, load_bgr
from tests.support import synthetic_scene


def test_psnr_and_ssim_of_identical_and_noisy_images() -> None:
    """Identical images give SSIM 1 and no PSNR; noise lowers SSIM and gives a finite PSNR."""
    clean = synthetic_scene()
    assert metrics.ssim(clean, clean) == pytest.approx(1.0, abs=1e-6)
    assert metrics.psnr(clean, clean) is None
    noisy = np.clip(clean.astype(np.float32) + np.random.default_rng(0).normal(0, 15, clean.shape), 0, 255).astype(
        np.uint8
    )
    assert 0.2 < (metrics.ssim(clean, noisy) or 0) < 0.95
    assert 20 < (metrics.psnr(clean, noisy) or 0) < 30
    assert metrics.psnr(clean, clean[:50]) is None and metrics.ssim(clean, clean[:50]) is None


def test_ssim_matches_the_closed_form_for_a_constant_shift() -> None:
    """For two flat images SSIM equals the luminance term (2*m1*m2 + C1) / (m1^2 + m2^2 + C1)."""
    a = np.full((40, 40, 3), 100, np.uint8)
    b = np.full((40, 40, 3), 120, np.uint8)
    c1 = (0.01 * 255) ** 2
    expected = (2 * 100 * 120 + c1) / (100**2 + 120**2 + c1)
    assert metrics.ssim(a, b) == pytest.approx(expected, abs=1e-3)


def test_lightness_helpers() -> None:
    """Mean L tracks brightness and contrast is the std of L."""
    dark, bright = np.full((8, 8, 3), 30, np.uint8), np.full((8, 8, 3), 200, np.uint8)
    assert metrics.mean_l(dark) < metrics.mean_l(bright)
    assert metrics.contrast_l(bright) == pytest.approx(0.0, abs=1e-6)


def test_preview_store_saves_downscaled_webps_and_expires_them(settings: Settings) -> None:
    """Display images are at most 1024 px; old previews are purged and unknown ids answer 404."""
    store = PreviewStore(settings, ttl_s=60)
    big = np.zeros((2000, 3000, 3), np.uint8)
    links = store.save(big, big, big)
    assert links.overlay_url and links.before_url.endswith("before.webp")
    shown = cv2.imread(str(store.path(links.preview_id, "after")))
    assert max(shown.shape[:2]) == 1024
    old = store.root / links.preview_id
    stamp = time.time() - 120
    for file in old.iterdir():
        os.utime(file, (stamp, stamp))
    os.utime(old, (stamp, stamp))
    with pytest.raises(ApiError) as expired:
        store.path(links.preview_id, "before")
    assert expired.value.code == "preview_expired"
    store.save(big[:10, :10], big[:10, :10])
    assert not old.exists()
    for bad_id, kind in (("../x", "before"), ("pv_x", "../etc")):
        with pytest.raises(ApiError):
            store.path(bad_id, kind)


def test_load_bgr_reads_images_and_rejects_garbage(tmp_path: Path) -> None:
    """PNG decodes; garbage raises `ImageReadError`; `fit_max_side` never upscales."""
    path = tmp_path / "a.png"
    cv2.imwrite(str(path), synthetic_scene())
    assert load_bgr(path).shape == (120, 160, 3)
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"not an image")
    with pytest.raises(ImageReadError):
        load_bgr(junk)
    small = np.zeros((10, 20, 3), np.uint8)
    assert fit_max_side(small, 100) is small
    assert fit_max_side(np.zeros((100, 400, 3), np.uint8), 200).shape[:2] == (50, 200)
