"""Privacy engine (PV-02, PV-03, PV-04): blur geometry, detector decoding and tiling, tested without real weights."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pytest

from app.services.preprocess.privacy.engine import plate_lpd
from app.services.preprocess.privacy.engine.blur import BlurParams, blur_regions, expand_box, kernel_size
from app.services.preprocess.privacy.engine.face_yunet import FaceParams, YuNetFaceDetector
from app.services.preprocess.privacy.engine.plate_lpd import LpdPlateDetector, PlateParams
from app.services.preprocess.privacy.engine.tiling import merge_regions, tile_windows
from app.services.preprocess.privacy.engine.types import Region
from app.shared.types import BBox


def textured(width: int = 200, height: int = 160) -> np.ndarray:
    """High-frequency noise so blur has something to remove."""
    return np.random.default_rng(3).integers(0, 256, (height, width, 3), dtype=np.uint8)


def laplacian_variance(image: np.ndarray) -> float:
    """Sharpness measure."""
    return float(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def test_blur_changes_only_the_box_and_removes_detail() -> None:
    """PV-04: pixels outside the grown box are identical, inside the Laplacian variance drops by over 90 percent."""
    image = textured()
    box = BBox(60, 40, 120, 100)
    out, used = blur_regions(image, [box], BlurParams(margin=0.1))
    x1, y1, x2, y2 = used[0]
    assert (x1, y1, x2, y2) == (54, 34, 126, 106)
    mask = np.ones(image.shape[:2], bool)
    mask[y1:y2, x1:x2] = False
    assert np.array_equal(out[mask], image[mask])
    assert (out[y1:y2, x1:x2] != image[y1:y2, x1:x2]).any()
    assert laplacian_variance(out[y1:y2, x1:x2]) < 0.1 * laplacian_variance(image[y1:y2, x1:x2])
    assert out is not image and used == [(54, 34, 126, 106)]


def test_blur_clips_boxes_at_the_border_and_skips_tiny_ones() -> None:
    """A box hanging over the edge is clipped; a one-pixel box is ignored; the input is never modified."""
    image = textured()
    before = image.copy()
    out, used = blur_regions(image, [BBox(-30, -30, 40, 40), BBox(100, 100, 101, 101)], BlurParams(margin=0.0))
    assert used == [(0, 0, 40, 40)]
    assert np.array_equal(image, before) and (out[0:40, 0:40] != image[0:40, 0:40]).any()


def test_expand_box_and_kernel_size() -> None:
    """Margins are per side; kernels are odd, at least 15 and scale with the box and strength."""
    assert expand_box(BBox(100, 100, 200, 160), 0.15, 400, 400) == (85, 91, 215, 169)
    assert expand_box(BBox(0, 0, 10, 10), 0.5, 12, 12) == (0, 0, 12, 12)
    assert kernel_size(10, 10, 1.0) == 15
    assert (
        kernel_size(200, 100, 1.0) == 101 and kernel_size(200, 100, 2.0) % 2 == 1 and kernel_size(200, 100, 2.0) == 201
    )


def test_tile_windows_cover_the_image_with_overlap() -> None:
    """2x2 windows stay inside the image, cover every pixel and overlap by about 10 percent of a tile."""
    windows = tile_windows(1000, 800)
    assert len(windows) == 4 and all(0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 800 for x0, y0, x1, y1 in windows)
    coverage = np.zeros((800, 1000), bool)
    for x0, y0, x1, y1 in windows:
        coverage[y0:y1, x0:x1] = True
    assert coverage.all()
    assert windows[0] == (0, 0, 550, 440) and windows[3] == (450, 360, 1000, 800)


def test_merge_regions_keeps_the_best_of_duplicates() -> None:
    """Two overlapping boxes collapse to the higher score; distant boxes stay."""
    a = Region(BBox(10, 10, 50, 50), 0.7)
    b = Region(BBox(12, 12, 52, 52), 0.9)
    far = Region(BBox(200, 200, 240, 240), 0.6)
    kept = merge_regions([a, b, far], 0.3)
    assert sorted(r.score for r in kept) == [0.6, 0.9]


class FakeFaceNet:
    """Stands in for `cv2.FaceDetectorYN`: reports one face at fixed relative coordinates of whatever it is given."""

    def __init__(self) -> None:
        self.sizes: list[tuple[int, int]] = []

    def setInputSize(self, size: tuple[int, int]) -> None:  # noqa: N802 - OpenCV name
        self.sizes.append(size)

    def detect(self, image: np.ndarray) -> tuple[int, np.ndarray]:
        height, width = image.shape[:2]
        row = np.zeros(15, np.float32)
        row[:4] = (width * 0.25, height * 0.25, width * 0.5, height * 0.5)
        row[-1] = 0.95
        return 1, row[None, :]


def test_face_detector_resizes_for_detection_and_scales_boxes_back() -> None:
    """PV-02: a 4000x2000 image is shown to the network at 1600 px; the box comes back in original pixels."""
    net = FakeFaceNet()
    detector = YuNetFaceDetector(None, FaceParams(detect_max_side=1600), net=net)  # type: ignore[arg-type]
    regions = detector.detect(np.zeros((2000, 4000, 3), np.uint8))
    assert net.sizes == [(1600, 800)]
    assert len(regions) == 1 and regions[0].box == pytest.approx(BBox(1000, 500, 3000, 1500))
    assert regions[0].score == pytest.approx(0.95)


def test_face_detector_tiling_finds_one_face_per_tile_and_merges_duplicates() -> None:
    """With tiling the fake net answers once per tile plus once for the whole image."""
    net = FakeFaceNet()
    detector = YuNetFaceDetector(None, FaceParams(tile=True), net=net)  # type: ignore[arg-type]
    regions = detector.detect(np.zeros((800, 1000, 3), np.uint8))
    assert len(net.sizes) == 5
    assert len(regions) >= 4  # one face per tile (and the central one of the full image) after merging


def test_lpd_prior_count_matches_the_zoo_grid() -> None:
    """For the zoo's 320x240 input the priors number 4385 (30x40x3 + 15x20x2 + 7x10x2 + 3x5x3)."""
    priors = plate_lpd.generate_priors(320, 240)
    assert priors.shape == (4385, 4)
    assert priors[0] == pytest.approx([0.5 * 8 / 320, 0.5 * 8 / 240, 10 / 320, 10 / 240])


def planted_heads(size: tuple[int, int], index: int, offsets: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Network outputs with one confident prior whose corner offsets (in prior units / 0.1) are given."""
    priors = plate_lpd.generate_priors(*size)
    loc = np.zeros((len(priors), 14), np.float32)
    conf = np.zeros((len(priors), 2), np.float32)
    iou = np.zeros((len(priors), 1), np.float32)
    loc[index, 4:6], loc[index, 6:8] = offsets[0:2], offsets[2:4]
    loc[index, 10:12], loc[index, 12:14] = offsets[4:6], offsets[6:8]
    conf[index, 1], iou[index, 0] = 0.9, 0.9
    return loc, conf, iou


def test_lpd_decode_matches_hand_computed_corners() -> None:
    """PV-03 (synthetic golden): corners are (prior + loc * 0.1 * prior_size) * input_size, score sqrt(cls * iou)."""
    size = (320, 240)
    priors = plate_lpd.generate_priors(*size)
    index = 1000
    offsets = [-5.0, -2.0, 5.0, -2.0, -5.0, 2.0, 5.0, 2.0]
    loc, conf, iou = planted_heads(size, index, offsets)
    dets = plate_lpd.decode(loc, conf, iou, priors, size)
    cx, cy, pw, ph = (float(v) for v in priors[index])
    expected_first = ((cx + -5.0 * 0.1 * pw) * 320, (cy + -2.0 * 0.1 * ph) * 240)
    assert dets[index, 0:2] == pytest.approx(expected_first)
    assert dets[index, 8] == pytest.approx(0.9)
    kept = plate_lpd.select(dets, PlateParams(score_threshold=0.8))
    assert kept.shape == (1, 9)


class FakePlateNet:
    """Stands in for the ONNX network: returns planted heads for whatever input size it last saw."""

    def __init__(self, supported: set[tuple[int, int]] | None = None) -> None:
        self.size = (0, 0)
        self.supported = supported
        self.sizes_seen: list[tuple[int, int]] = []

    def setInput(self, blob: np.ndarray) -> None:  # noqa: N802
        self.size = (blob.shape[3], blob.shape[2])
        self.sizes_seen.append(self.size)

    def forward(self, names: list[str]) -> Any:
        assert names == ["loc", "conf", "iou"]
        if self.supported is not None and self.size not in self.supported:
            return np.zeros((10, 14)), np.zeros((10, 2)), np.zeros((10, 1))  # wrong row count
        priors = plate_lpd.generate_priors(*self.size)
        index = len(priors) // 3
        return planted_heads(self.size, index, [-5.0, -2.0, 5.0, -2.0, -5.0, 2.0, 5.0, 2.0])


def test_lpd_detector_scales_corners_to_the_original_image() -> None:
    """A plate found at network size comes back as a quad and a box in original pixels."""
    net = FakePlateNet()
    detector = LpdPlateDetector(None, PlateParams(detect_max_side=640), net=net)  # type: ignore[arg-type]
    image = np.zeros((960, 1280, 3), np.uint8)
    regions = detector.detect(image)
    assert net.sizes_seen[0] == (640, 512)
    assert len(regions) == 1 and regions[0].quad is not None and len(regions[0].quad) == 4
    size = net.sizes_seen[0]
    priors = plate_lpd.generate_priors(*size)
    cx, cy, pw, ph = (float(v) for v in priors[len(priors) // 3])
    x_left = (cx - 0.5 * pw) * 640 * 2  # the leftmost corner, scaled from 640 to 1280 pixels
    assert regions[0].box.x1 == pytest.approx(x_left)
    assert regions[0].box.x2 > regions[0].box.x1 and regions[0].score == pytest.approx(0.9)


def test_lpd_detector_falls_back_to_the_zoo_size_when_the_model_rejects_the_input() -> None:
    """If the network only works at 320x240 the detector retries there instead of failing."""
    net = FakePlateNet(supported={(320, 240)})
    detector = LpdPlateDetector(None, PlateParams(), net=net)  # type: ignore[arg-type]
    regions = detector.detect(np.zeros((480, 640, 3), np.uint8))
    assert net.sizes_seen[-1] == (320, 240) and len(regions) == 1
