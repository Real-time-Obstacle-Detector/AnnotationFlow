"""Compression algorithms (CP-01, CP-02): sizes shrink as documented, flags reach `imencode`, boxes move exactly."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pytest

from app.services.preprocess.compress.engine import (
    avif,
    capabilities,
    chroma_subsampling,
    color_quantization,
    jpeg,
    letterbox,
    png,
    resize,
    webp,
)
from app.services.preprocess.compress.engine.registry import ALGORITHMS
from app.services.preprocess.compress.engine.types import AlgorithmUnavailableError
from app.shared.cvimage import decode
from app.shared.types import BBox
from tests.support import synthetic_scene


def photo(width: int = 320, height: int = 240) -> np.ndarray:
    """A colourful textured scene so codecs have something to compress."""
    rng = np.random.default_rng(5)
    base = synthetic_scene(width, height, seed=5)
    return np.clip(base.astype(np.int16) + rng.integers(-12, 12, base.shape), 0, 255).astype(np.uint8)


def test_resize_max_side_keeps_aspect_and_never_upscales_by_default() -> None:
    """A 320x240 image limited to 160 becomes 160x120; a larger limit leaves it alone unless `upscale`."""
    image = photo()
    out = resize.apply(image, resize.Params(max_side=192))
    assert out.image.shape[:2] == (144, 192)
    assert resize.apply(image, resize.Params(max_side=1280)).geometry is None
    enlarged = resize.apply(image, resize.Params(max_side=640, upscale=True))
    assert enlarged.image.shape[:2] == (480, 640)


def test_resize_modes_scale_and_exact() -> None:
    """`scale` multiplies both sides and `exact` stretches to the given size."""
    image = photo()
    assert resize.apply(image, resize.Params(mode="scale", factor=0.5)).image.shape[:2] == (120, 160)
    assert resize.apply(image, resize.Params(mode="exact", width=100, height=50)).image.shape[:2] == (50, 100)
    with pytest.raises(ValueError):
        resize.Params(mode="exact", width=100)


def test_resize_box_transform_is_numerically_exact() -> None:
    """A box in a 320x240 image maps by the scale factors: 192/320 = 0.6 and 144/240 = 0.6."""
    result = resize.apply(photo(), resize.Params(max_side=192))
    assert result.geometry is not None
    box = result.geometry.transform_box(BBox(100, 50, 200, 150))
    assert box == pytest.approx(BBox(60.0, 30.0, 120.0, 90.0))
    # A box partly outside is clipped to the new image.
    assert result.geometry.transform_box(BBox(-10, -10, 400, 300)) == BBox(0.0, 0.0, 192.0, 144.0)


def test_letterbox_pads_to_square_with_value_and_moves_boxes() -> None:
    """320x240 into 640: scale 2, 160 px of padding top and bottom; a drawn rectangle lands where the box says."""
    image = np.zeros((240, 320, 3), np.uint8)
    image[60:120, 80:160] = (0, 255, 0)  # rectangle x 80..160, y 60..120
    result = letterbox.apply(image, letterbox.Params(size=640, pad_value=114))
    out, geometry = result.image, result.geometry
    assert out.shape == (640, 640, 3) and geometry is not None
    assert (geometry.scale_x, geometry.pad_x, geometry.pad_y) == (2.0, 0.0, 80.0)
    assert (out[0, 0] == 114).all() and (out[639, 639] == 114).all()
    box = geometry.transform_box(BBox(80, 60, 160, 120))
    assert box == BBox(160.0, 200.0, 320.0, 320.0)
    green = np.argwhere(out[..., 1] > 127)  # bilinear upscaling blurs the edge by one pixel
    found = (green[:, 1].min(), green[:, 0].min(), green[:, 1].max() + 1, green[:, 0].max() + 1)
    assert found == pytest.approx((160, 200, 320, 320), abs=1)


def test_letterbox_not_centered_and_upscaling() -> None:
    """With `center` off the padding is right and bottom; a small image is enlarged to fit."""
    result = letterbox.apply(np.zeros((100, 50, 3), np.uint8), letterbox.Params(size=200, center=False))
    assert result.geometry is not None and (result.geometry.pad_x, result.geometry.pad_y) == (0.0, 0.0)
    assert result.geometry.scale_y == 2.0 and result.image.shape[:2] == (200, 200)


def spy_imencode(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[int]]]:
    """Record the extension and flags of every `cv2.imencode` call."""
    calls: list[tuple[str, list[int]]] = []
    real = cv2.imencode

    def fake(ext: str, image: np.ndarray, params: list[int] | None = None) -> Any:
        calls.append((ext, list(params or [])))
        return real(ext, image, params or [])

    monkeypatch.setattr(cv2, "imencode", fake)
    return calls


def test_jpeg_flags_reach_imencode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Quality, progressive, optimize, separate luma/chroma and sampling are all passed through."""
    calls = spy_imencode(monkeypatch)
    jpeg.apply(
        photo(),
        jpeg.Params(quality=70, progressive=False, optimize=True, luma_quality=80, chroma_quality=40, sampling="422"),
    )
    ext, flags = calls[-1]
    pairs = dict(zip(flags[::2], flags[1::2], strict=True))
    assert ext == ".jpg"
    assert pairs[cv2.IMWRITE_JPEG_QUALITY] == 70 and pairs[cv2.IMWRITE_JPEG_PROGRESSIVE] == 0
    assert pairs[cv2.IMWRITE_JPEG_OPTIMIZE] == 1 and pairs[cv2.IMWRITE_JPEG_LUMA_QUALITY] == 80
    assert pairs[cv2.IMWRITE_JPEG_CHROMA_QUALITY] == 40
    assert pairs[cv2.IMWRITE_JPEG_SAMPLING_FACTOR] == cv2.IMWRITE_JPEG_SAMPLING_FACTOR_422


def test_jpeg_quality_and_optimize_change_size_as_documented() -> None:
    """Lower quality is smaller; optimised Huffman tables never grow the file; the result decodes."""
    image = photo()
    high = jpeg.apply(image, jpeg.Params(quality=95)).encoded
    low = jpeg.apply(image, jpeg.Params(quality=40)).encoded
    assert high is not None and low is not None and len(low) < len(high)
    plain = jpeg.apply(image, jpeg.Params(optimize=False, progressive=False)).encoded
    tuned = jpeg.apply(image, jpeg.Params(optimize=True, progressive=False)).encoded
    assert plain is not None and tuned is not None and len(tuned) <= len(plain)
    assert decode(low).shape == image.shape


def test_chroma_subsampling_420_is_smaller_than_444() -> None:
    """Halving chroma both ways shrinks a colourful JPEG; the sampling constant names exist in this build."""
    image = photo()
    big = chroma_subsampling.apply(image, chroma_subsampling.Params(sampling="444")).encoded
    small = chroma_subsampling.apply(image, chroma_subsampling.Params(sampling="420")).encoded
    assert big is not None and small is not None and len(small) < len(big)
    assert set(capabilities.jpeg_sampling_constants()) == {"444", "422", "420", "411", "440"}


def test_webp_lossy_lossless_and_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lossless sends quality 101; lossy is smaller than lossless on a photo."""
    calls = spy_imencode(monkeypatch)
    lossless = webp.apply(photo(), webp.Params(lossless=True)).encoded
    assert calls[-1] == (".webp", [cv2.IMWRITE_WEBP_QUALITY, 101])
    lossy = webp.apply(photo(), webp.Params(quality=60)).encoded
    assert calls[-1][1] == [cv2.IMWRITE_WEBP_QUALITY, 60]
    assert lossless is not None and lossy is not None and len(lossy) < len(lossless)


def test_png_is_lossless_and_level_nine_is_not_larger_than_level_zero() -> None:
    """PNG keeps every pixel; compression level only changes size."""
    image = photo()
    level0 = png.apply(image, png.Params(level=0)).encoded
    level9 = png.apply(image, png.Params(level=9, strategy="filtered")).encoded
    assert level0 is not None and level9 is not None and len(level9) < len(level0)
    assert np.array_equal(decode(level9), image)


def test_avif_reports_unavailable_when_the_build_lacks_libavif(monkeypatch: pytest.MonkeyPatch) -> None:
    """CP-02: a failing probe makes the algorithm unavailable and `apply` raise a typed error, not crash."""

    def broken(ext: str, image: np.ndarray, params: list[int] | None = None) -> Any:
        raise cv2.error("could not find encoder for the specified extension")

    capabilities.avif_available.cache_clear()
    monkeypatch.setattr(cv2, "imencode", broken)
    try:
        assert capabilities.avif_available() is False
        assert avif.availability() == (False, "opencv_built_without_avif")
        with pytest.raises(AlgorithmUnavailableError) as raised:
            avif.apply(photo(), avif.Params())
        assert raised.value.reason == "opencv_built_without_avif"
    finally:
        capabilities.avif_available.cache_clear()


def test_avif_flags_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a working probe the AVIF flags reach the encoder."""
    capabilities.avif_available.cache_clear()
    seen: list[list[int]] = []

    def fake(ext: str, image: np.ndarray, params: list[int] | None = None) -> Any:
        seen.append(list(params or []))
        return True, np.frombuffer(b"avifdata", np.uint8)

    monkeypatch.setattr(cv2, "imencode", fake)
    try:
        result = avif.apply(photo(), avif.Params(quality=55, speed=8, depth=10))
        assert result.encoded == b"avifdata" and result.ext == ".avif"
        assert seen[-1] == [cv2.IMWRITE_AVIF_QUALITY, 55, cv2.IMWRITE_AVIF_SPEED, 8, cv2.IMWRITE_AVIF_DEPTH, 10]
    finally:
        capabilities.avif_available.cache_clear()


def test_kmeans_quantization_limits_colours_and_is_deterministic() -> None:
    """At most K distinct colours, the same seed gives the same image, and the size is kept."""
    image = photo()
    params = color_quantization.Params(k=8)
    first = color_quantization.quantize(image, params)
    assert len(np.unique(first.reshape(-1, 3), axis=0)) <= 8 and first.shape == image.shape
    assert np.array_equal(first, color_quantization.quantize(image, params))


def test_bit_depth_quantization_masks_low_bits() -> None:
    """Keeping 3 bits leaves only multiples of 32."""
    out = color_quantization.quantize(photo(), color_quantization.Params(method="bit_depth", bits=3))
    assert set(np.unique(out)) <= set(range(0, 256, 32))


def test_png_shrinks_after_quantization() -> None:
    """Fewer colours make a smaller PNG (the documented use of quantisation)."""
    image = photo()
    quantised = color_quantization.quantize(image, color_quantization.Params(k=16))
    full = png.apply(image, png.Params()).encoded
    small = png.apply(quantised, png.Params()).encoded
    assert full is not None and small is not None and len(small) < len(full)


def test_registry_lists_the_eight_algorithms() -> None:
    """Every documented algorithm is registered, in order, with a schema carrying defaults."""
    assert list(ALGORITHMS) == [
        "resize",
        "letterbox",
        "jpeg",
        "webp",
        "avif",
        "png",
        "chroma_subsampling",
        "color_quantization",
    ]
    schema = ALGORITHMS["resize"].info.schema()
    assert schema["properties"]["max_side"]["default"] == 1280
