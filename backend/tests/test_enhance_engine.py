"""Enhancement ops (EN-01): each op changes pixels the way its card promises."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.services.preprocess.enhance.engine import (
    bilateral,
    clahe,
    denoise_nlm,
    detail_enhance,
    gamma,
    unsharp,
    white_balance,
)
from app.services.preprocess.enhance.engine.registry import OPS
from app.shared.metrics import contrast_l, mean_l
from tests.support import synthetic_scene


def laplacian_variance(image: np.ndarray) -> float:
    """Sharpness measure."""
    return float(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def test_clahe_raises_contrast_of_a_low_contrast_image() -> None:
    """A washed-out scene gets a larger std of L."""
    flat = (synthetic_scene().astype(np.float32) * 0.1 + 110).astype(np.uint8)
    out = clahe.apply(flat, clahe.Params(clip_limit=8.0))
    assert contrast_l(out) > contrast_l(flat) * 1.3
    assert out.shape == flat.shape


def test_gamma_lut_is_monotonic_and_brightens_for_gamma_above_one() -> None:
    """The table never decreases and gamma 2 lifts the mean of a dark image."""
    from app.shared.cvimage import gamma_lut

    table = gamma_lut(1.7).astype(int)
    assert (np.diff(table) >= 0).all() and table[0] == 0 and table[255] == 255
    dark = synthetic_scene(dark=True)
    assert mean_l(gamma.apply(dark, gamma.Params(gamma=2.0))) > mean_l(dark)


def test_auto_gamma_moves_mean_towards_mid_grey() -> None:
    """Auto mode brightens a dark image and darkens a bright one."""
    dark = synthetic_scene(dark=True)
    bright = np.clip(synthetic_scene().astype(np.int16) + 90, 0, 255).astype(np.uint8)
    assert abs(mean_l(gamma.apply(dark, gamma.Params(auto=True))) - 128) < abs(mean_l(dark) - 128)
    assert abs(mean_l(gamma.apply(bright, gamma.Params(auto=True))) - 128) < abs(mean_l(bright) - 128)


def test_gray_world_equalises_channel_means() -> None:
    """After full gray-world balance the three channel means agree within one level."""
    tinted = np.clip(synthetic_scene().astype(np.float32) * np.array([0.6, 0.9, 1.1]), 0, 255).astype(np.uint8)
    out = white_balance.apply(tinted, white_balance.Params())
    means = out.reshape(-1, 3).mean(axis=0)
    assert means.max() - means.min() <= 1.0


def test_white_balance_strength_zero_is_identity_and_white_patch_reaches_255() -> None:
    """`strength=0` keeps the image; white patch stretches the 99th percentile to 255."""
    image = synthetic_scene()
    assert np.array_equal(white_balance.apply(image, white_balance.Params(strength=0.0)), image)
    out = white_balance.apply(image // 2, white_balance.Params(method="white_patch"))
    assert np.percentile(out.reshape(-1, 3), 99, axis=0).min() >= 250


def test_nlm_and_bilateral_reduce_noise() -> None:
    """Both denoisers move a noisy image closer to the clean one."""
    clean = synthetic_scene(seed=1)
    noisy = np.clip(clean.astype(np.float32) + np.random.default_rng(2).normal(0, 20, clean.shape), 0, 255).astype(
        np.uint8
    )
    base = float(np.abs(noisy.astype(int) - clean).mean())
    nlm = denoise_nlm.apply(noisy, denoise_nlm.Params(h=10))
    bil = bilateral.apply(noisy, bilateral.Params())
    assert float(np.abs(nlm.astype(int) - clean).mean()) < base * 0.8
    assert float(np.abs(bil.astype(int) - clean).mean()) < base


def test_unsharp_increases_laplacian_variance_and_threshold_protects_flat_areas() -> None:
    """Sharpening adds detail; a high threshold changes fewer pixels."""
    soft = cv2.GaussianBlur(synthetic_scene(), (0, 0), 2.0)
    sharp = unsharp.apply(soft, unsharp.Params(amount=1.5))
    assert laplacian_variance(sharp) > laplacian_variance(soft)
    guarded = unsharp.apply(soft, unsharp.Params(amount=1.5, threshold=20))
    assert (guarded != soft).any(axis=2).sum() < (sharp != soft).any(axis=2).sum()


def test_detail_enhance_keeps_shape_and_changes_pixels() -> None:
    """`cv2.detailEnhance` returns the same size with different pixels."""
    image = synthetic_scene()
    out = detail_enhance.apply(image, detail_enhance.Params())
    assert out.shape == image.shape and not np.array_equal(out, image)


def test_even_windows_are_rejected_and_registry_lists_all_ops_in_chain_order() -> None:
    """NLM windows must be odd; the registry order follows the suggested chain."""
    with pytest.raises(ValueError):
        denoise_nlm.Params(template_window=8)
    assert list(OPS) == ["white_balance", "gamma", "clahe", "denoise_nlm", "bilateral", "unsharp", "detail_enhance"]
    for entry in OPS.values():
        schema = entry.info.schema()
        assert schema["type"] == "object" and all("default" in p for p in schema["properties"].values())
