"""Augmentation ops (AG-01): deterministic outputs and numerically exact box transforms."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.services.preprocess.augment.engine import (
    brightness_contrast,
    flip,
    gamma,
    gaussian_blur,
    hsv_shift,
    median_blur,
    motion_blur,
    noise,
    rotate,
)
from app.services.preprocess.augment.engine.registry import OPS, copy_labels, sample_params
from app.services.preprocess.augment.engine.seeds import rng_for, seed_for
from app.shared.types import BBox
from tests.support import synthetic_scene

RNG = np.random.default_rng(0)


def scene() -> np.ndarray:
    """A 160x120 test scene."""
    return synthetic_scene(160, 120, seed=2)


def test_flip_twice_and_rotate_four_times_are_identity() -> None:
    """Mirroring twice and turning 90 degrees four times give the original pixels."""
    image = scene()
    for axis in ("horizontal", "vertical"):
        once = flip.apply(image, flip.Params(axis=axis), RNG)  # type: ignore[arg-type]
        assert not np.array_equal(once, image)
        assert np.array_equal(flip.apply(once, flip.Params(axis=axis), RNG), image)  # type: ignore[arg-type]
    turned = image
    for _ in range(4):
        turned = rotate.apply(turned, rotate.Params(angle=90), RNG)
    assert np.array_equal(turned, image)
    assert rotate.apply(image, rotate.Params(angle=90), RNG).shape[:2] == (160, 120)
    assert rotate.apply(image, rotate.Params(angle=180), RNG).shape[:2] == (120, 160)


def marked_image() -> tuple[np.ndarray, BBox]:
    """A black 160x120 image with a green rectangle at x 20..60, y 10..40 and its box."""
    image = np.zeros((120, 160, 3), np.uint8)
    image[10:40, 20:60] = (0, 255, 0)
    return image, BBox(20, 10, 60, 40)


def green_box(image: np.ndarray) -> BBox:
    """Bounding box of the green pixels."""
    ys, xs = np.nonzero(image[..., 1] == 255)
    return BBox(float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))


@pytest.mark.parametrize(
    ("module", "params"),
    [
        (flip, flip.Params(axis="horizontal")),
        (flip, flip.Params(axis="vertical")),
        (rotate, rotate.Params(angle=90)),
        (rotate, rotate.Params(angle=180)),
        (rotate, rotate.Params(angle=270)),
    ],
)
def test_box_transforms_land_exactly_on_the_moved_pixels(module: object, params: object) -> None:
    """The transformed box equals the bounding box of the moved marker, for every flip and rotation."""
    image, box = marked_image()
    out = module.apply(image, params, RNG)  # type: ignore[attr-defined]
    moved = module.transform_box(box, params, 160, 120)  # type: ignore[attr-defined]
    assert moved == green_box(out)


def test_flip_box_numbers() -> None:
    """Spot check by hand: horizontal flip of x 20..60 in a 160-wide image is x 100..140."""
    assert flip.transform_box(BBox(20, 10, 60, 40), flip.Params(axis="horizontal"), 160, 120) == BBox(100, 10, 140, 40)
    assert flip.transform_box(BBox(20, 10, 60, 40), flip.Params(axis="vertical"), 160, 120) == BBox(20, 80, 60, 110)
    assert rotate.transform_box(BBox(20, 10, 60, 40), rotate.Params(angle=90), 160, 120) == BBox(80, 20, 110, 60)


def test_noise_std_matches_sigma_and_is_reproducible() -> None:
    """On mid grey the difference has std close to sigma; the same stream gives the same image."""
    grey = np.full((200, 200, 3), 128, np.uint8)
    out = noise.apply(grey, noise.Params(sigma=12), np.random.default_rng(1))
    assert float((out.astype(float) - 128).std()) == pytest.approx(12, abs=0.6)
    again = noise.apply(grey, noise.Params(sigma=12), np.random.default_rng(1))
    assert np.array_equal(out, again)


def test_salt_pepper_and_speckle() -> None:
    """Salt and pepper hits about `amount` of the pixels with 0 or 255; speckle leaves black black."""
    grey = np.full((200, 200, 3), 128, np.uint8)
    out = noise.apply(grey, noise.Params(kind="salt_pepper", amount=0.05), np.random.default_rng(2))
    hit = ((out == 0).all(axis=2) | (out == 255).all(axis=2)).mean()
    assert hit == pytest.approx(0.05, abs=0.01)
    black = np.zeros((20, 20, 3), np.uint8)
    assert not noise.apply(black, noise.Params(kind="speckle"), np.random.default_rng(3)).any()


def test_photometric_ops_move_brightness_the_documented_way() -> None:
    """Gamma 0.7 darkens, alpha/beta brighten, negative beta clips at zero instead of wrapping."""
    image = scene()
    assert gamma.apply(image, gamma.Params(gamma=0.7), RNG).mean() < image.mean()
    assert brightness_contrast.apply(image, brightness_contrast.Params(alpha=1.0, beta=30), RNG).mean() > image.mean()
    dark = brightness_contrast.apply(
        np.full((4, 4, 3), 20, np.uint8), brightness_contrast.Params(alpha=1.0, beta=-100), RNG
    )
    assert (dark == 0).all()


def test_hsv_shift_wraps_hue_and_clips() -> None:
    """Shifting pure red's hue by 60 units (120 degrees) gives green; value is clipped at 255."""
    red = np.zeros((4, 4, 3), np.uint8)
    red[...] = (0, 0, 255)
    out = hsv_shift.apply(red, hsv_shift.Params(hue=60, saturation=0, value=50), RNG)
    assert tuple(out[0, 0]) == (0, 255, 0)
    assert (
        hsv_shift.apply(red, hsv_shift.Params(hue=-1, saturation=0, value=0), RNG)[0, 0].tolist() != red[0, 0].tolist()
    )


def test_blurs_reduce_detail_and_median_removes_salt_and_pepper() -> None:
    """Every blur lowers the Laplacian variance; a median filter cleans pepper noise."""

    def sharpness(image: np.ndarray) -> float:
        return float(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())

    image = scene()
    for out in (
        gaussian_blur.apply(image, gaussian_blur.Params(kernel=7), RNG),
        motion_blur.apply(image, motion_blur.Params(length=15, angle=30), RNG),
        median_blur.apply(image, median_blur.Params(kernel=5), RNG),
    ):
        assert sharpness(out) < sharpness(image)
    peppered = noise.apply(np.full((60, 60, 3), 128, np.uint8), noise.Params(kind="salt_pepper", amount=0.02), RNG)
    cleaned = median_blur.apply(peppered, median_blur.Params(kernel=3), RNG)
    assert (cleaned == 128).mean() > (peppered == 128).mean()


def test_motion_blur_kernel_is_normalised_and_follows_the_angle() -> None:
    """The kernel sums to one; at 0 degrees it is a row, at 90 a column."""
    horizontal = motion_blur.kernel(motion_blur.Params(length=9, angle=0))
    vertical = motion_blur.kernel(motion_blur.Params(length=9, angle=90))
    assert horizontal.sum() == pytest.approx(1.0) and vertical.sum() == pytest.approx(1.0)
    assert np.count_nonzero(horizontal[4]) == 9 and np.count_nonzero(vertical[:, 4]) == 9


def test_even_kernels_are_rejected() -> None:
    """Gaussian and median kernels must be odd."""
    with pytest.raises(ValueError):
        gaussian_blur.Params(kernel=4)
    with pytest.raises(ValueError):
        median_blur.Params(kernel=6)


def test_seeds_are_stable_and_distinct() -> None:
    """The same triple gives the same seed; changing any part changes it."""
    assert seed_for(42, "a.jpg", "0:noise") == seed_for(42, "a.jpg", "0:noise")
    assert (
        len({seed_for(42, "a.jpg", "0:noise"), seed_for(43, "a.jpg", "0:noise"), seed_for(42, "b.jpg", "0:noise")}) == 3
    )
    assert rng_for(1, "k", "o").integers(0, 1000) == rng_for(1, "k", "o").integers(0, 1000)


def test_random_ranges_are_sampled_inside_bounds_and_odd_kernels_stay_odd() -> None:
    """Float ranges stay within bounds, integer ranges give integers and `step: 2` fields give odd values."""
    rng = np.random.default_rng(7)
    sigmas = [sample_params(OPS["noise"], {}, {"sigma": [5, 15]}, rng).model_dump()["sigma"] for _ in range(50)]
    assert all(5 <= value <= 15 for value in sigmas) and len(set(sigmas)) > 10
    kernels = {sample_params(OPS["median_blur"], {}, {"kernel": [3, 9]}, rng).model_dump()["kernel"] for _ in range(60)}
    assert kernels == {3, 5, 7, 9}
    shifts = {sample_params(OPS["hsv_shift"], {}, {"hue": [-10, 10]}, rng).model_dump()["hue"] for _ in range(80)}
    assert all(isinstance(v, int) and -10 <= v <= 10 for v in shifts)
    with pytest.raises(ValueError):
        sample_params(OPS["flip"], {}, {"axis": [0, 1]}, rng)


def test_copy_labels_are_unique() -> None:
    """Variants are named by axis and angle; repeated labels get a counter."""
    labels = copy_labels(
        [
            ("flip", {"axis": "horizontal"}),
            ("flip", {"axis": "vertical"}),
            ("rotate", {"angle": 180}),
            ("noise", {}),
            ("noise", {"sigma": 20}),
        ]
    )
    assert labels == ["flip-h", "flip-v", "rotate-180", "noise", "noise-2"]
