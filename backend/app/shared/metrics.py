"""Image quality metrics shared by the pre-processing previews.

PSNR uses `cv2.PSNR`. SSIM is the classic Wang et al. index on grayscale with an
11x11 Gaussian window (sigma 1.5), averaged over the valid (un-padded) area.
`mean_l` and `contrast_l` describe brightness and contrast on the L channel of LAB
(OpenCV scales L to 0..255); contrast is the standard deviation of L.
"""

from __future__ import annotations

import cv2
import numpy as np

_C1 = (0.01 * 255) ** 2
_C2 = (0.03 * 255) ** 2
_WINDOW = 11
_SIGMA = 1.5


def psnr(a: np.ndarray, b: np.ndarray) -> float | None:
    """Return the PSNR in dB between two same-size images, or `None` when they are identical or differ in size."""
    if a.shape != b.shape:
        return None
    if np.array_equal(a, b):
        return None
    return float(cv2.PSNR(a, b))


def ssim(a: np.ndarray, b: np.ndarray) -> float | None:
    """Return the mean SSIM (0..1) of two same-size images, or `None` when the sizes differ or are too small."""
    if a.shape != b.shape or min(a.shape[:2]) < _WINDOW:
        return None
    x, y = _gray(a), _gray(b)
    mu_x = cv2.GaussianBlur(x, (_WINDOW, _WINDOW), _SIGMA)
    mu_y = cv2.GaussianBlur(y, (_WINDOW, _WINDOW), _SIGMA)
    sigma_xx = cv2.GaussianBlur(x * x, (_WINDOW, _WINDOW), _SIGMA) - mu_x * mu_x
    sigma_yy = cv2.GaussianBlur(y * y, (_WINDOW, _WINDOW), _SIGMA) - mu_y * mu_y
    sigma_xy = cv2.GaussianBlur(x * y, (_WINDOW, _WINDOW), _SIGMA) - mu_x * mu_y
    numerator = (2 * mu_x * mu_y + _C1) * (2 * sigma_xy + _C2)
    denominator = (mu_x * mu_x + mu_y * mu_y + _C1) * (sigma_xx + sigma_yy + _C2)
    pad = _WINDOW // 2
    index = (numerator / denominator)[pad:-pad, pad:-pad]
    return float(index.mean())


def _gray(image: np.ndarray) -> np.ndarray:
    """Return a float32 grayscale copy of a BGR or gray image."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float32)


def lightness(image: np.ndarray) -> np.ndarray:
    """Return the L channel (0..255) of a BGR image."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[..., 0]


def mean_l(image: np.ndarray) -> float:
    """Return the mean L of a BGR image."""
    return float(lightness(image).mean())


def contrast_l(image: np.ndarray) -> float:
    """Return the standard deviation of L (the contrast measure used by the enhancement preview)."""
    return float(lightness(image).std())


def round_or_none(value: float | None, digits: int = 2) -> float | None:
    """Round a metric for JSON output, keeping `None`."""
    return None if value is None else round(value, digits)
