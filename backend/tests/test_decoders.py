"""WR-05: golden-tensor tests for every decoder and numeric NMS tests against a reference implementation."""

from __future__ import annotations

import numpy as np
import pytest

from runtimes.datatypes import DecodeOptions, PredictParams, PrepMeta
from runtimes.wrappers.decoders import DECODERS, get_decoder
from runtimes.wrappers.decoders.nms import box_iou, class_wise_nms, nms
from runtimes.wrappers.decoders.yolo import yolox_grid

# A 320x160 image letterboxed into 640x640: scale 2, vertical padding of 160 px on each side.
LETTERBOX = PrepMeta(orig_w=320, orig_h=160, in_w=640, in_h=640, scale_x=2.0, scale_y=2.0, pad_x=0.0, pad_y=160.0)
PARAMS = PredictParams(conf=0.25, iou=0.5, max_det=300)


def reference_nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> list[int]:
    """Obvious O(n^2) NMS used as the oracle."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    kept: list[int] = []
    for i in order:
        if all(box_iou(boxes[i], boxes[j][None, :])[0] <= thr for j in kept):
            kept.append(i)
    return kept


def v8_tensor(rows: list[tuple[float, float, float, float, list[float]]], channels_first: bool = True) -> np.ndarray:
    """Build a yolo_v8 output from `(cx, cy, w, h, class scores)` rows."""
    data = np.array([[cx, cy, w, h, *scores] for cx, cy, w, h, scores in rows], dtype=np.float32)
    return (data.T if channels_first else data)[None]


def test_yolo_v8_decodes_filters_and_undoes_letterbox() -> None:
    tensor = v8_tensor(
        [
            (100, 300, 40, 60, [0.9, 0.1]),  # class 0
            (102, 301, 40, 60, [0.8, 0.1]),  # duplicate of the first: suppressed by NMS
            (400, 400, 100, 100, [0.1, 0.7]),  # class 1
            (500, 500, 10, 10, [0.1, 0.1]),  # below conf
        ]
    )
    out = DECODERS["yolo_v8"]([tensor], LETTERBOX, PARAMS, DecodeOptions(num_classes=2))
    assert out.class_ids.tolist() == [0, 1]
    assert out.scores == pytest.approx([0.9, 0.7])
    # (100, 300, 40, 60) in input px -> x 40..60, y (270-160)/2 .. (330-160)/2 in the original image
    assert out.boxes[0] == pytest.approx([40, 55, 60, 85])
    assert out.boxes[1] == pytest.approx([175, 95, 225, 145])


def test_yolo_v8_transposed_layout_gives_same_result() -> None:
    rows = [(100, 300, 40, 60, [0.9, 0.1]), (400, 400, 100, 100, [0.1, 0.7])]
    first = DECODERS["yolo_v8"]([v8_tensor(rows)], LETTERBOX, PARAMS, DecodeOptions(num_classes=2))
    second = DECODERS["yolo_v8"](
        [v8_tensor(rows, channels_first=False)], LETTERBOX, PARAMS, DecodeOptions(num_classes=2)
    )
    assert first.boxes == pytest.approx(second.boxes)
    assert first.class_ids.tolist() == second.class_ids.tolist()


def test_yolo_v8_class_filter_and_normalised_boxes() -> None:
    rows = [(0.25, 0.5, 0.0625, 0.0937, [0.9, 0.1]), (0.5, 0.5, 0.2, 0.2, [0.1, 0.7])]
    only_one = PredictParams(conf=0.25, iou=0.5, class_ids=(1,))
    out = DECODERS["yolo_v8"]([v8_tensor(rows)], LETTERBOX, only_one, DecodeOptions(normalized=True, num_classes=2))
    assert out.class_ids.tolist() == [1]
    # centre (0.5, 0.5) of the 640 input is the image centre; width 0.2 * 640 / scale 2 = 64
    assert out.boxes[0] == pytest.approx([128, 48, 192, 112])


def test_yolo_v8_max_det_caps_output() -> None:
    rows = [(50 + 60 * i, 200, 20, 20, [0.9 - 0.01 * i, 0.0]) for i in range(8)]
    out = DECODERS["yolo_v8"](
        [v8_tensor(rows)], LETTERBOX, PredictParams(conf=0.1, iou=0.5, max_det=3), DecodeOptions()
    )
    assert len(out) == 3
    assert out.scores.tolist() == sorted(out.scores.tolist(), reverse=True)


def test_yolo_e2e_thresholds_without_nms() -> None:
    tensor = np.array(
        [[[10, 170, 30, 190, 0.9, 1], [10, 170, 30, 190, 0.8, 1], [0, 0, 0, 0, 0.0, 0]]], dtype=np.float32
    )
    out = DECODERS["yolo_e2e"]([tensor], LETTERBOX, PARAMS, DecodeOptions())
    assert len(out) == 2  # duplicates survive: end-to-end models do their own suppression
    assert out.boxes[0] == pytest.approx([5, 5, 15, 15])
    assert out.class_ids.tolist() == [1, 1]


def test_yolo_e2e_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"\(1, K, 6\)"):
        DECODERS["yolo_e2e"]([np.zeros((1, 10, 7), dtype=np.float32)], LETTERBOX, PARAMS, DecodeOptions())


def test_yolo_v5_multiplies_objectness_and_class() -> None:
    tensor = np.array([[[100, 300, 40, 60, 0.5, 0.2, 0.9], [400, 400, 60, 60, 0.4, 0.5, 0.1]]], dtype=np.float32)
    out = DECODERS["yolo_v5"]([tensor], LETTERBOX, PredictParams(conf=0.3, iou=0.5), DecodeOptions())
    assert out.class_ids.tolist() == [1]  # 0.5 * 0.9 = 0.45 kept; 0.4 * 0.5 = 0.2 dropped
    assert out.scores == pytest.approx([0.45])


def test_yolox_grid_and_decode() -> None:
    meta = PrepMeta(orig_w=64, orig_h=64, in_w=64, in_h=64)
    grid, strides = yolox_grid(64, 64)
    assert grid.shape == (64 + 16 + 4, 2) and strides[0, 0] == 8 and strides[-1, 0] == 32
    tensor = np.zeros((1, 84, 8), dtype=np.float32)
    tensor[0, :, 4] = 0.0
    index = 2 * 8 + 3  # stride 8 cell (x=3, y=2)
    tensor[0, index, :4] = [0.5, 0.5, np.log(2), np.log(3)]
    tensor[0, index, 4] = 0.9
    tensor[0, index, 5:] = [0.1, 0.0, 0.8]
    out = DECODERS["yolox"]([tensor], meta, PARAMS, DecodeOptions())
    assert out.class_ids.tolist() == [2]
    assert out.scores == pytest.approx([0.72])
    assert out.boxes[0] == pytest.approx([20, 8, 36, 32])


def test_yolox_rejects_wrong_row_count() -> None:
    meta = PrepMeta(orig_w=64, orig_h=64, in_w=64, in_h=64)
    with pytest.raises(ValueError, match="grid has 84 cells"):
        DECODERS["yolox"]([np.zeros((1, 50, 7), dtype=np.float32)], meta, PARAMS, DecodeOptions())


def test_detr_softmax_drops_no_object_column() -> None:
    meta = PrepMeta(orig_w=200, orig_h=100, in_w=200, in_h=100)
    logits = np.full((1, 3, 3), -10.0, dtype=np.float32)  # 2 classes + no-object
    logits[0, 0, 1] = 10.0  # query 0: class 1
    logits[0, 1, 2] = 10.0  # query 1: no object
    logits[0, 2, 0] = 10.0  # query 2: class 0
    boxes = np.array([[[0.5, 0.5, 0.5, 0.5], [0.1, 0.1, 0.1, 0.1], [0.25, 0.5, 0.1, 0.2]]], dtype=np.float32)
    out = DECODERS["detr"]([logits, boxes], meta, PARAMS, DecodeOptions(num_classes=2))
    assert sorted(out.class_ids.tolist()) == [0, 1]
    by_class = {int(c): b for c, b in zip(out.class_ids, out.boxes, strict=True)}
    assert by_class[1] == pytest.approx([50, 25, 150, 75])
    assert by_class[0] == pytest.approx([40, 40, 60, 60])


def test_detr_sigmoid_uses_flat_top_k_and_boxes_by_name() -> None:
    meta = PrepMeta(orig_w=100, orig_h=100, in_w=100, in_h=100)
    logits = np.full((1, 2, 3), -10.0, dtype=np.float32)
    logits[0, 0, 0] = 5.0
    logits[0, 0, 2] = 4.0  # the same query may yield two classes with sigmoid heads
    boxes = np.array([[[0.5, 0.5, 0.2, 0.2], [0.9, 0.9, 0.1, 0.1]]], dtype=np.float32)
    out = DECODERS["detr"](
        [boxes, logits], meta, PARAMS, DecodeOptions(num_classes=3, output_names=("pred_boxes", "logits"))
    )
    assert sorted(out.class_ids.tolist()) == [0, 2]
    assert out.boxes[0] == pytest.approx([40, 40, 60, 60])


def test_detr_rejects_ambiguous_outputs() -> None:
    meta = PrepMeta(orig_w=10, orig_h=10, in_w=10, in_h=10)
    with pytest.raises(ValueError, match="could not tell"):
        DECODERS["detr"]([np.zeros((1, 2, 4)), np.zeros((1, 2, 4))], meta, PARAMS, DecodeOptions())


def test_ssd_reads_normalised_yxyx_and_count() -> None:
    meta = PrepMeta(orig_w=200, orig_h=100, in_w=200, in_h=100)
    boxes = np.array([[[0.1, 0.2, 0.5, 0.6], [0.0, 0.0, 1.0, 1.0], [0.3, 0.3, 0.4, 0.4]]], dtype=np.float32)
    classes = np.array([[3.0, 1.0, 2.0]], dtype=np.float32)
    scores = np.array([[0.9, 0.8, 0.95]], dtype=np.float32)
    count = np.array([2.0], dtype=np.float32)
    out = DECODERS["ssd"]([boxes, classes, scores, count], meta, PARAMS, DecodeOptions())
    assert out.class_ids.tolist() == [3, 1]  # the third row is beyond `num_detections`
    assert out.boxes[0] == pytest.approx([40, 10, 120, 50])


def test_ssd_finds_outputs_by_name() -> None:
    meta = PrepMeta(orig_w=100, orig_h=100, in_w=100, in_h=100)
    names = ("TFLite_Detection_PostProcess:3", "TFLite_Detection_PostProcess:1_scores", "x_classes", "detection_boxes")
    tensors = [
        np.array([1.0]),
        np.array([[0.7]], dtype=np.float32),
        np.array([[4.0]], dtype=np.float32),
        np.array([[[0.0, 0.0, 0.5, 0.5]]], dtype=np.float32),
    ]
    out = DECODERS["ssd"](tensors, meta, PARAMS, DecodeOptions(output_names=names))
    assert out.class_ids.tolist() == [4] and out.scores == pytest.approx([0.7])


def test_get_decoder_rejects_unknown_layout() -> None:
    assert get_decoder("yolo_v8") is DECODERS["yolo_v8"]
    with pytest.raises(KeyError, match="unknown output layout"):
        get_decoder("nope")


@pytest.mark.parametrize("seed", range(5))
def test_nms_matches_reference(seed: int) -> None:
    rng = np.random.default_rng(seed)
    centres = rng.uniform(20, 80, size=(60, 2))
    sizes = rng.uniform(5, 30, size=(60, 2))
    boxes = np.concatenate([centres - sizes / 2, centres + sizes / 2], axis=1).astype(np.float32)
    scores = rng.uniform(0.1, 1.0, size=60).astype(np.float32)
    for threshold in (0.3, 0.5, 0.7):
        assert nms(boxes, scores, threshold).tolist() == reference_nms(boxes, scores, threshold)


def test_class_wise_nms_keeps_overlapping_boxes_of_different_classes() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [0, 0, 10, 10]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    classes = np.array([0, 0, 1])
    assert class_wise_nms(boxes, scores, classes, 0.5).tolist() == [0, 2]
    assert class_wise_nms(boxes, scores, classes, 0.5, max_det=1).tolist() == [0]
    assert class_wise_nms(np.zeros((0, 4), dtype=np.float32), np.zeros(0), np.zeros(0, dtype=np.int64), 0.5).size == 0
