"""Detection metrics implemented from scratch (COCO-style).

Why not just call ``model.val()``?
  * The COCO baseline cannot be scored by Ultralytics on a 6-class dataset
    (class-count mismatch), but we must score it to make the improvement claim.
  * We need per-image match records for error analysis (TP / FP / FN galleries).
  * One evaluator for baseline and fine-tuned model keeps the comparison fair.

Conventions
-----------
boxes   : float arrays of shape (N, 4) in pixel [x1, y1, x2, y2]
classes : int arrays, indices into ``class_names``
scores  : float arrays in [0, 1]

AP is the COCO 101-point interpolated average precision, computed per class
with greedy score-ordered matching (each GT may be matched at most once).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

EPS = 1e-9


# --------------------------------------------------------------------------- #
# Containers
# --------------------------------------------------------------------------- #
@dataclass
class ImageDetections:
    image: str
    width: int
    height: int
    gt_boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    gt_classes: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int64))
    pred_boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    pred_classes: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int64))
    pred_scores: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.gt_boxes = np.asarray(self.gt_boxes, dtype=np.float32).reshape(-1, 4)
        self.pred_boxes = np.asarray(self.pred_boxes, dtype=np.float32).reshape(-1, 4)
        self.gt_classes = np.asarray(self.gt_classes, dtype=np.int64).ravel()
        self.pred_classes = np.asarray(self.pred_classes, dtype=np.int64).ravel()
        self.pred_scores = np.asarray(self.pred_scores, dtype=np.float32).ravel()
        assert len(self.gt_boxes) == len(self.gt_classes)
        assert len(self.pred_boxes) == len(self.pred_classes) == len(self.pred_scores)

    def to_dict(self) -> dict:
        return {
            "image": self.image,
            "width": self.width,
            "height": self.height,
            "gt_boxes": self.gt_boxes.tolist(),
            "gt_classes": self.gt_classes.tolist(),
            "pred_boxes": self.pred_boxes.tolist(),
            "pred_classes": self.pred_classes.tolist(),
            "pred_scores": self.pred_scores.tolist(),
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ImageDetections":
        return cls(
            image=d["image"],
            width=d["width"],
            height=d["height"],
            gt_boxes=np.array(d.get("gt_boxes", []), dtype=np.float32),
            gt_classes=np.array(d.get("gt_classes", []), dtype=np.int64),
            pred_boxes=np.array(d.get("pred_boxes", []), dtype=np.float32),
            pred_classes=np.array(d.get("pred_classes", []), dtype=np.int64),
            pred_scores=np.array(d.get("pred_scores", []), dtype=np.float32),
            meta=d.get("meta", {}) or {},
        )


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU matrix between (N,4) and (M,4) xyxy boxes."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)

    ax1, ay1, ax2, ay2 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx1, by1, bx2, by2 = b[:, 0][None], b[:, 1][None], b[:, 2][None], b[:, 3][None]

    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = iw * ih

    area_a = np.clip(ax2 - ax1, 0, None) * np.clip(ay2 - ay1, 0, None)
    area_b = np.clip(bx2 - bx1, 0, None) * np.clip(by2 - by1, 0, None)
    union = area_a + area_b - inter
    return np.where(union > 0, inter / np.maximum(union, EPS), 0.0)


def box_area(boxes: np.ndarray) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


# --------------------------------------------------------------------------- #
# Matching
# --------------------------------------------------------------------------- #
def match_image(
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    pred_boxes: np.ndarray,
    pred_classes: np.ndarray,
    pred_scores: np.ndarray,
    iou_threshold: float = 0.5,
    class_agnostic: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Greedy score-ordered matching.

    Returns ``(is_tp, matched_gt_index, iou_of_match)`` aligned with predictions.
    """
    n_pred = len(pred_boxes)
    is_tp = np.zeros(n_pred, dtype=bool)
    matched_gt = np.full(n_pred, -1, dtype=np.int64)
    matched_iou = np.zeros(n_pred, dtype=np.float64)
    if n_pred == 0 or len(gt_boxes) == 0:
        return is_tp, matched_gt, matched_iou

    ious = box_iou(pred_boxes, gt_boxes)
    used = np.zeros(len(gt_boxes), dtype=bool)
    order = np.argsort(-np.asarray(pred_scores), kind="stable")

    for pi in order:
        if class_agnostic:
            candidates = np.where(~used)[0]
        else:
            candidates = np.where((~used) & (gt_classes == pred_classes[pi]))[0]
        if candidates.size == 0:
            continue
        local = ious[pi, candidates]
        best = int(np.argmax(local))
        if local[best] >= iou_threshold:
            gj = int(candidates[best])
            is_tp[pi] = True
            matched_gt[pi] = gj
            matched_iou[pi] = local[best]
            used[gj] = True
    return is_tp, matched_gt, matched_iou


# --------------------------------------------------------------------------- #
# Average precision
# --------------------------------------------------------------------------- #
def precision_recall_curve(
    is_tp: np.ndarray, scores: np.ndarray, n_gt: int
) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative precision/recall after sorting predictions by score."""
    if n_gt == 0 or len(is_tp) == 0:
        return np.array([0.0]), np.array([1.0])
    order = np.argsort(-np.asarray(scores), kind="stable")
    tp = np.asarray(is_tp, dtype=np.float64)[order]
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(1.0 - tp)
    recall = tp_cum / max(n_gt, 1)
    precision = tp_cum / np.maximum(tp_cum + fp_cum, EPS)
    return precision, recall


def average_precision(is_tp: np.ndarray, scores: np.ndarray, n_gt: int) -> float:
    """COCO 101-point interpolated AP. Returns 0.0 when there are no GT boxes."""
    if n_gt == 0:
        return 0.0
    precision, recall = precision_recall_curve(is_tp, scores, n_gt)
    # Make precision monotonically decreasing (right-to-left envelope).
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    rec_points = np.linspace(0.0, 1.0, 101)
    idx = np.searchsorted(recall, rec_points, side="left")
    idx = np.clip(idx, 0, len(precision) - 1)
    sampled = np.where(recall[idx] >= rec_points - 1e-9, precision[idx], 0.0)
    return float(np.mean(sampled))


def _class_gather(
    dets: Sequence[ImageDetections], class_id: int, iou_thr: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, list[tuple[int, int, int, float]]]:
    """Collect predictions/TP flags for one class across all images."""
    all_tp: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_img_idx: list[np.ndarray] = []
    n_gt = 0
    matches: list[tuple[int, int, int, float]] = []

    for i, d in enumerate(dets):
        gt_mask = d.gt_classes == class_id
        n_gt += int(gt_mask.sum())
        if len(d.pred_boxes) == 0:
            continue
        tp, matched, ious = match_image(
            d.gt_boxes, d.gt_classes, d.pred_boxes, d.pred_classes, d.pred_scores, iou_thr
        )
        keep = d.pred_classes == class_id
        if not np.any(keep):
            continue
        pidx = np.where(keep)[0]
        all_tp.append(tp[pidx])
        all_scores.append(d.pred_scores[pidx])
        all_img_idx.append(np.full(len(pidx), i, dtype=np.int64))
        for pi in pidx:
            matches.append((i, int(pi), int(matched[pi]), float(ious[pi])))

    if not all_tp:
        return np.zeros(0, bool), np.zeros(0), np.zeros(0, np.int64), n_gt, matches
    return (
        np.concatenate(all_tp),
        np.concatenate(all_scores),
        np.concatenate(all_img_idx),
        n_gt,
        matches,
    )


def _prf_at_conf(
    dets: Sequence[ImageDetections], class_names: Sequence[str], conf: float, iou_thr: float
) -> dict:
    """Micro-averaged precision / recall / F1 at a fixed confidence threshold."""
    tp_total = 0
    fp_total = 0
    n_gt_total = 0
    for d in dets:
        keep = d.pred_scores >= conf
        pb = d.pred_boxes[keep]
        pc = d.pred_classes[keep]
        ps = d.pred_scores[keep]
        tp, _, _ = match_image(d.gt_boxes, d.gt_classes, pb, pc, ps, iou_thr)
        tp_total += int(tp.sum())
        fp_total += int((~tp).sum())
        n_gt_total += len(d.gt_boxes)
    precision = tp_total / max(tp_total + fp_total, 1)
    recall = tp_total / max(n_gt_total, 1)
    f1 = 2 * precision * recall / max(precision + recall, EPS)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": tp_total,
        "fp": fp_total,
        "fn": int(n_gt_total - tp_total),
        "n_gt": int(n_gt_total),
    }


def _mean_ap(
    dets: Sequence[ImageDetections], n_classes: int, iou_thresholds: Iterable[float]
) -> float:
    aps = []
    for thr in iou_thresholds:
        for c in range(n_classes):
            is_tp, scores, _, n_gt, _ = _class_gather(dets, c, thr)
            if n_gt == 0:
                continue
            aps.append(average_precision(is_tp, scores, n_gt))
    return float(np.mean(aps)) if aps else 0.0


def mean_average_precision(
    dets: Sequence[ImageDetections], n_classes: int, iou: float = 0.5
) -> float:
    """Public helper used by the baseline-vs-finetuned paired bootstrap."""
    return _mean_ap(dets, n_classes, [iou])


# --------------------------------------------------------------------------- #
# Main evaluator
# --------------------------------------------------------------------------- #
def evaluate_detections(
    dets: Sequence[ImageDetections],
    class_names: Sequence[str],
    conf: float = 0.25,
    iou: float = 0.50,
    ap_iou_min: float = 0.50,
    ap_iou_max: float = 0.95,
    ap_iou_steps: int = 10,
    bootstrap: int = 0,
    seed: int = 42,
) -> dict:
    """Full evaluation report as a JSON-serialisable dict."""
    class_names = list(class_names)
    n_classes = len(class_names)
    iou_thresholds = np.linspace(ap_iou_min, ap_iou_max, ap_iou_steps).round(4).tolist()

    per_class: dict[str, dict] = {}
    for c, name in enumerate(class_names):
        ap_by_thr: dict[str, float | None] = {}
        for thr in iou_thresholds:
            is_tp, scores, _, n_gt, _ = _class_gather(dets, c, thr)
            ap_by_thr[f"{thr:.2f}"] = (
                None if n_gt == 0 else round(average_precision(is_tp, scores, n_gt), 6)
            )

        valid_aps = [v for v in ap_by_thr.values() if v is not None]
        is_tp50, scores50, _, n_gt50, _ = _class_gather(dets, c, iou)
        n_pred50 = int(np.sum(scores50 >= conf))

        # Per-class P/R/F1 at the operating confidence.
        keep_tp = scores50 >= conf
        tp_c = int(is_tp50[keep_tp].sum())
        fp_c = int((~is_tp50[keep_tp]).sum())
        prec_c = tp_c / max(tp_c + fp_c, 1)
        rec_c = tp_c / max(n_gt50, 1)
        f1_c = 2 * prec_c * rec_c / max(prec_c + rec_c, EPS)

        per_class[name] = {
            "ap50": ap_by_thr.get("0.50"),
            "ap75": ap_by_thr.get("0.75"),
            "ap50_95": float(np.mean(valid_aps)) if valid_aps else None,
            "precision": float(prec_c),
            "recall": float(rec_c),
            "f1": float(f1_c),
            "n_gt": int(n_gt50),
            "n_pred": n_pred50,
            "tp": tp_c,
            "fp": fp_c,
            "fn": int(max(n_gt50 - tp_c, 0)),
        }

    valid_ap50 = [v["ap50"] for v in per_class.values() if v["ap50"] is not None]
    valid_ap5095 = [v["ap50_95"] for v in per_class.values() if v["ap50_95"] is not None]
    overall_prf = _prf_at_conf(dets, class_names, conf, iou)

    result: dict[str, Any] = {
        "n_images": len(dets),
        "n_gt": int(sum(len(d.gt_boxes) for d in dets)),
        "n_classes": n_classes,
        "class_names": class_names,
        "conf": conf,
        "iou": iou,
        "iou_thresholds": iou_thresholds,
        "map50": float(np.mean(valid_ap50)) if valid_ap50 else 0.0,
        "map50_95": float(np.mean(valid_ap5095)) if valid_ap5095 else 0.0,
        "precision": overall_prf["precision"],
        "recall": overall_prf["recall"],
        "f1": overall_prf["f1"],
        "tp": overall_prf["tp"],
        "fp": overall_prf["fp"],
        "fn": overall_prf["fn"],
        "per_class": per_class,
        "coverage": class_agnostic_coverage(dets, class_names, conf=conf, iou=iou),
    }

    if bootstrap and bootstrap > 0:
        result["map50_ci95"] = bootstrap_ci(
            dets, n_classes, bootstrap=bootstrap, seed=seed, iou=0.5
        )

    return result


def class_agnostic_coverage(
    dets: Sequence[ImageDetections],
    class_names: Sequence[str],
    conf: float = 0.25,
    iou: float = 0.50,
) -> dict:
    """How many GT vehicles are localised at all, ignoring the predicted label.

    This is the fair way to describe a COCO baseline on classes it was never
    trained on: it may draw a box on a rickshaw (as 'car'), so class-agnostic
    recall > 0 even though rickshaw AP = 0.
    """
    covered = 0
    total = 0
    by_class = {name: {"covered": 0, "n_gt": 0} for name in class_names}
    for d in dets:
        keep = d.pred_scores >= conf
        if len(d.gt_boxes):
            tp, matched, _ = match_image(
                d.gt_boxes, d.gt_classes, d.pred_boxes[keep], d.pred_classes[keep],
                d.pred_scores[keep], iou, class_agnostic=True,
            )
            covered_gt = {int(matched[i]) for i in range(len(tp)) if tp[i]}
            total += len(d.gt_boxes)
            covered += len(covered_gt)
            for gi, gc in enumerate(d.gt_classes):
                name = class_names[int(gc)]
                by_class[name]["n_gt"] += 1
                by_class[name]["covered"] += int(gi in covered_gt)
    for name, s in by_class.items():
        s["recall"] = s["covered"] / s["n_gt"] if s["n_gt"] else None
    return {
        "covered": covered,
        "n_gt": total,
        "recall": covered / total if total else 0.0,
        "per_class": by_class,
    }


def bootstrap_ci(
    dets: Sequence[ImageDetections],
    n_classes: int,
    bootstrap: int = 300,
    seed: int = 42,
    iou: float = 0.5,
    alpha: float = 0.05,
) -> dict:
    """Image-level bootstrap 95% CI for mAP@0.5."""
    if not dets:
        return {"low": 0.0, "high": 0.0, "mean": 0.0, "n": 0}
    rng = np.random.default_rng(seed)
    n = len(dets)
    values = np.empty(bootstrap, dtype=np.float64)
    for b in range(bootstrap):
        idx = rng.integers(0, n, size=n)
        sample = [dets[i] for i in idx]
        values[b] = _mean_ap(sample, n_classes, [iou])
    return {
        "low": float(np.quantile(values, alpha / 2)),
        "high": float(np.quantile(values, 1 - alpha / 2)),
        "mean": float(np.mean(values)),
        "n": int(bootstrap),
    }


# --------------------------------------------------------------------------- #
# Confusion matrix & error buckets
# --------------------------------------------------------------------------- #
def confusion_matrix(
    dets: Sequence[ImageDetections],
    class_names: Sequence[str],
    conf: float = 0.25,
    iou: float = 0.50,
    extra_pred_names: Sequence[str] | None = None,
    class_agnostic: bool = True,
) -> np.ndarray:
    """Rows = ground truth (K + background), cols = prediction (K + extras + background).

    With ``class_agnostic=True`` (default) a prediction is assigned to a GT box
    by IoU alone, so the matrix shows *what label the model put on a rickshaw*
    (e.g. rickshaw -> other_vehicle for a COCO model). With ``False`` only
    same-class matches count as assignments.

    ``extra_pred_names`` supports a COCO baseline, which may label a rickshaw as
    "car". Such predictions get their own column so their mass is visible
    instead of being silently dropped.
    """
    k = len(class_names)
    extras = list(extra_pred_names or [])
    total = k + len(extras) + 1
    bg = total - 1
    mat = np.zeros((total, total), dtype=np.int64)
    for d in dets:
        keep = d.pred_scores >= conf
        pb, pc, ps = d.pred_boxes[keep], d.pred_classes[keep], d.pred_scores[keep]
        tp, matched, _ = match_image(
            d.gt_boxes, d.gt_classes, pb, pc, ps, iou, class_agnostic=class_agnostic
        )
        matched_gt = set()
        for pi in range(len(pb)):
            pc_i = int(pc[pi])
            if pc_i >= bg:
                pc_i = bg  # unknown predicted class counts as background column
            if tp[pi]:
                gi = int(matched[pi])
                matched_gt.add(gi)
                mat[int(d.gt_classes[gi]), pc_i] += 1
            else:
                mat[bg, pc_i] += 1  # background -> predicted
        for gi in range(len(d.gt_boxes)):
            if gi not in matched_gt:
                mat[int(d.gt_classes[gi]), bg] += 1  # GT -> missed
    return mat


def pr_curve_points(
    dets: Sequence[ImageDetections], class_names: Sequence[str], iou: float = 0.5
) -> dict[str, dict]:
    """Per-class precision/recall arrays (score-sorted) for PR-curve plots."""
    out: dict[str, dict] = {}
    for c, name in enumerate(class_names):
        is_tp, scores, _, n_gt, _ = _class_gather(dets, c, iou)
        if n_gt == 0 or len(scores) == 0:
            out[name] = {"precision": [], "recall": [], "n_gt": int(n_gt)}
            continue
        precision, recall = precision_recall_curve(is_tp, scores, n_gt)
        out[name] = {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "n_gt": int(n_gt),
        }
    return out


def error_buckets(
    dets: Sequence[ImageDetections],
    class_names: Sequence[str],
    conf: float = 0.25,
    iou: float = 0.50,
    night_brightness: float = 60.0,
    crowd_threshold: int = 8,
    small_area: float = 32 * 32,
    occlusion_threshold: float = 0.30,
) -> dict:
    """Aggregate TP/FP/FN counts for night / crowded / small / occluded subsets.

    Per-image ``meta`` may contain ``brightness`` (0-255 mean) and
    ``occlusion`` (list of per-GT-box occluded fractions), both optional.
    """
    buckets: dict[str, dict] = {}

    def bump(name: str, key: str, n: int = 1) -> None:
        b = buckets.setdefault(
            name, {"tp": 0, "fp": 0, "fn": 0, "n_images": 0, "n_gt": 0}
        )
        b[key] += n

    for d in dets:
        keep = d.pred_scores >= conf
        pb, pc, ps = d.pred_boxes[keep], d.pred_classes[keep], d.pred_scores[keep]
        tp, matched, _ = match_image(d.gt_boxes, d.gt_classes, pb, pc, ps, iou)

        brightness = float(d.meta.get("brightness", 128.0))
        n_gt = len(d.gt_boxes)
        occlusion = d.meta.get("occlusion") or [0.0] * n_gt
        areas = box_area(d.gt_boxes) if n_gt else np.zeros(0)

        names = ["all"]
        if brightness < night_brightness:
            names.append("night")
        if n_gt >= crowd_threshold:
            names.append("crowded")
        if n_gt and np.any(areas < small_area):
            names.append("small_objects")
        if n_gt and max(occlusion) >= occlusion_threshold:
            names.append("occluded")

        matched_gt = {int(matched[i]) for i in range(len(pb)) if tp[i]}
        for name in names:
            bump(name, "n_images")
            bump(name, "n_gt", n_gt)
            bump(name, "tp", int(tp.sum()))
            bump(name, "fp", int((~tp).sum()))
            bump(name, "fn", int(n_gt - len(matched_gt)))

    for b in buckets.values():
        b["precision"] = b["tp"] / max(b["tp"] + b["fp"], 1)
        b["recall"] = b["tp"] / max(b["n_gt"], 1)
        b["f1"] = 2 * b["precision"] * b["recall"] / max(b["precision"] + b["recall"], EPS)
    return buckets


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def results_table(result: dict, digits: int = 3) -> str:
    """Markdown per-class results table ready to paste in the report."""
    header = (
        "| Class | AP@0.5 | AP@0.75 | AP@0.5:0.95 | Precision | Recall | F1 | "
        "GT | Pred | TP | FP | FN |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    rows = []
    for name, m in result["per_class"].items():
        def f(v: float | None) -> str:
            return "n/a" if v is None else f"{v:.{digits}f}"

        rows.append(
            f"| {name} | {f(m['ap50'])} | {f(m['ap75'])} | {f(m['ap50_95'])} | "
            f"{f(m['precision'])} | {f(m['recall'])} | {f(m['f1'])} | "
            f"{m['n_gt']} | {m['n_pred']} | {m['tp']} | {m['fp']} | {m['fn']} |"
        )
    summary = (
        f"\n**Overall:** mAP@0.5 = {result['map50']:.{digits}f}, "
        f"mAP@0.5:0.95 = {result['map50_95']:.{digits}f}, "
        f"P = {result['precision']:.{digits}f}, R = {result['recall']:.{digits}f}, "
        f"F1 = {result['f1']:.{digits}f} "
        f"({result['n_images']} images, {result['n_gt']} GT boxes)\n"
    )
    return header + "\n".join(rows) + "\n" + summary
