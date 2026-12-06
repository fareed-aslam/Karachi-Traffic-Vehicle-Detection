"""Self-contained checks for src/metrics.py.

Run:  python tests/test_metrics.py
(no pytest required, but pytest will also collect the test_* functions)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics import (  # noqa: E402
    ImageDetections,
    average_precision,
    box_iou,
    class_agnostic_coverage,
    confusion_matrix,
    evaluate_detections,
    match_image,
)

CLASSES = ["rickshaw", "reserved_1", "bus"]


def _det(gt, gtc, pb, pc, ps, name="img.jpg"):
    return ImageDetections(
        image=name, width=640, height=480,
        gt_boxes=np.array(gt, dtype=np.float32).reshape(-1, 4),
        gt_classes=np.array(gtc, dtype=np.int64),
        pred_boxes=np.array(pb, dtype=np.float32).reshape(-1, 4),
        pred_classes=np.array(pc, dtype=np.int64),
        pred_scores=np.array(ps, dtype=np.float32),
    )


def test_iou_basics():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    iou = box_iou(a, b)[0]
    assert abs(iou[0] - 1.0) < 1e-6
    assert abs(iou[1] - (50 / 150)) < 1e-6
    assert iou[2] == 0.0


def test_perfect_predictions():
    dets = [
        _det([[10, 10, 110, 110]], [0], [[10, 10, 110, 110]], [0], [0.9]),
        _det([[0, 0, 50, 50]], [2], [[0, 0, 50, 50]], [2], [0.8]),
    ]
    r = evaluate_detections(dets, CLASSES, conf=0.25)
    assert abs(r["map50"] - 1.0) < 1e-6, r["map50"]
    assert abs(r["precision"] - 1.0) < 1e-6
    assert abs(r["recall"] - 1.0) < 1e-6
    assert r["per_class"]["rickshaw"]["ap50"] == 1.0


def test_missed_object_halves_recall():
    dets = [
        _det([[10, 10, 100, 100], [200, 200, 300, 300]], [0, 0],
             [[10, 10, 100, 100]], [0], [0.9]),
    ]
    r = evaluate_detections(dets, CLASSES, conf=0.25)
    assert abs(r["recall"] - 0.5) < 1e-6, r["recall"]
    assert 0.4 < r["per_class"]["rickshaw"]["ap50"] < 0.6


def test_wrong_class_scores_zero_but_is_covered():
    dets = [_det([[10, 10, 100, 100]], [0], [[10, 10, 100, 100]], [1], [0.9])]
    r = evaluate_detections(dets, CLASSES, conf=0.25)
    assert r["per_class"]["rickshaw"]["ap50"] == 0.0
    assert r["per_class"]["reserved_1"]["ap50"] is None  # no GT for this class
    assert abs(r["coverage"]["recall"] - 1.0) < 1e-6


def test_duplicate_prediction_is_false_positive():
    dets = [
        _det([[0, 0, 100, 100]], [0],
             [[0, 0, 100, 100], [1, 1, 101, 101]], [0, 0], [0.9, 0.8]),
    ]
    r = evaluate_detections(dets, CLASSES, conf=0.25)
    assert r["tp"] == 1 and r["fp"] == 1
    assert abs(r["precision"] - 0.5) < 1e-6


def test_ap_monotonic_and_bounded():
    is_tp = np.array([True, False, True, False, False])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    ap = average_precision(is_tp, scores, n_gt=3)
    assert 0.0 <= ap <= 1.0
    # Max recall is 2/3, so even perfect ranking caps AP near 0.555.
    assert abs(ap - 0.555) < 0.01, ap


def test_matching_respects_scores():
    tp, matched, ious = match_image(
        np.array([[0, 0, 10, 10]], float), np.array([0]),
        np.array([[0, 0, 10, 10], [0, 0, 10, 10]], float),
        np.array([0, 0]), np.array([0.5, 0.9]), 0.5,
    )
    assert tp.tolist() == [False, True]
    assert matched.tolist() == [-1, 0]


def test_confusion_matrix_counts():
    dets = [
        _det(
            [[0, 0, 100, 100], [200, 0, 300, 100]], [0, 1],
            [[0, 0, 100, 100], [400, 0, 500, 100]], [0, 1],
            [0.9, 0.8],
        )
    ]
    cm = confusion_matrix(dets, CLASSES, conf=0.25, iou=0.5)
    assert cm.shape == (4, 4)
    assert cm[0, 0] == 1     # rickshaw correct
    assert cm[1, 3] == 1     # second class missed
    assert cm[3, 1] == 1     # background -> second class (FP)


def test_confusion_shows_wrong_label():
    """A COCO-style 'other_vehicle' box on a rickshaw must be visible."""
    n = len(CLASSES)
    dets = [_det([[0, 0, 100, 100]], [0], [[0, 0, 100, 100]], [n], [0.9])]
    cm = confusion_matrix(dets, CLASSES, conf=0.25, iou=0.5,
                          extra_pred_names=["other_vehicle"])
    assert cm.shape == (n + 2, n + 2)
    assert cm[0, n] == 1


def test_empty_detections():
    dets = [_det([], [], [], [], [])]
    r = evaluate_detections(dets, CLASSES, conf=0.25)
    assert r["map50"] == 0.0
    assert r["n_gt"] == 0
    assert r["precision"] == 0.0


def run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"  PASS  {fn.__name__}")
    print(f"\n{len(tests)} metric tests passed.")


if __name__ == "__main__":
    run_all()
