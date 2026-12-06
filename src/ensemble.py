"""Weighted Box Fusion (WBF) ensemble of existing evaluated models.

No training. Reads the per-image prediction files produced by ``src.evaluate``,
fuses boxes class-wise across models, and scores the result with the same
COCO-style evaluator so it is directly comparable to E1/E2/E3/E4.

Usage
-----
    python -m src.ensemble --tags xl_yolo11l_768 xl_yolo11m_896 xl_yolo26m_768 --tag ensemble_e4e1e3
    python -m src.ensemble --tags ... --iou 0.55 --bootstrap 300
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .common import RESULTS_DIR, classes, load_config, setup_logger, write_json
from .metrics import ImageDetections, evaluate_detections, results_table

LOG = setup_logger("ensemble")


def _iou_one(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-9)


def wbf_class(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.55,
              score_mode: str = "mean", consensus_bonus: float = 0.0):
    """Weighted Box Fusion for one class. Returns fused boxes and scores."""
    if len(boxes) == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
    order = np.argsort(-scores)
    clusters: list[tuple[list[int], np.ndarray]] = []
    for i in order:
        best_j, best_iou = -1, 0.0
        for j, (_, fused) in enumerate(clusters):
            val = float(_iou_one(fused, boxes[i][None])[0])
            if val > best_iou:
                best_iou, best_j = val, j
        if best_j >= 0 and best_iou >= iou_thr:
            inds, _ = clusters[best_j]
            inds.append(int(i))
            w = scores[inds]
            clusters[best_j] = (inds, np.average(boxes[inds], axis=0, weights=w))
        else:
            clusters.append(([int(i)], boxes[i].copy()))

    out_b, out_s = [], []
    for inds, fused in clusters:
        out_b.append(fused)
        base = float(np.max(scores[inds])) if score_mode == "max" else float(np.mean(scores[inds]))
        extra = consensus_bonus * (len(inds) - 1)
        out_s.append(min(1.0, base + extra))
    return np.asarray(out_b, np.float32), np.asarray(out_s, np.float32)


def fuse_image(preds_per_model: list[dict], class_names: list[str], iou_thr: float,
               score_mode: str = "mean", consensus_bonus: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuse one image's predictions from several models."""
    boxes, scores, labels = [], [], []
    for p in preds_per_model:
        b = np.asarray(p.get("pred_boxes", []), np.float32).reshape(-1, 4)
        s = np.asarray(p.get("pred_scores", []), np.float32)
        c = np.asarray(p.get("pred_classes", []), np.int64)
        if len(b):
            boxes.append(b)
            scores.append(s)
            labels.append(c)
    if not boxes:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.int64), np.zeros((0,), np.float32)

    boxes = np.concatenate(boxes)
    scores = np.concatenate(scores)
    labels = np.concatenate(labels)

    fb, fs, fl = [], [], []
    for c in np.unique(labels):
        mask = labels == c
        b, s = wbf_class(boxes[mask], scores[mask], iou_thr, score_mode, consensus_bonus)
        if len(b):
            fb.append(b)
            fs.append(s)
            fl.append(np.full(len(b), c, np.int64))
    return (np.concatenate(fb), np.concatenate(fl), np.concatenate(fs))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--tag", default="ensemble")
    ap.add_argument("--iou", type=float, default=0.55)
    ap.add_argument("--score-mode", default="mean", choices=["mean", "max"])
    ap.add_argument("--consensus-bonus", type=float, default=0.0,
                    help="score bonus per extra model that agrees on a box")
    ap.add_argument("--bootstrap", type=int, default=300)
    args = ap.parse_args()

    cfg = load_config()
    class_names = list(cfg["classes"])

    per_model: list[dict[str, dict]] = []
    for tag in args.tags:
        p = RESULTS_DIR / f"eval_{tag}_per_image.json"
        if not p.exists():
            raise SystemExit(f"missing {p}; merge that model's per-image JSON first")
        rows = json.loads(p.read_text(encoding="utf-8"))
        per_model.append({Path(r["image"]).name: r for r in rows})
        LOG.info("%s: %d images", tag, len(rows))

    common = set(per_model[0])
    for m in per_model[1:]:
        common &= set(m)
    names = sorted(common)
    LOG.info("common images: %d", len(names))

    dets: list[ImageDetections] = []
    for name in names:
        base = ImageDetections.from_dict(per_model[0][name])
        preds = [m[name] for m in per_model]
        b, c, s = fuse_image(preds, class_names, args.iou, args.score_mode, args.consensus_bonus)
        base.pred_boxes = b
        base.pred_classes = c
        base.pred_scores = s
        dets.append(base)

    result = evaluate_detections(
        dets, class_names,
        conf=float(cfg["eval"].get("conf", 0.25)),
        iou=float(cfg["eval"].get("iou", 0.50)),
        bootstrap=args.bootstrap,
        seed=int(cfg["split"].get("seed", 42)),
    )
    result.update({
        "tag": args.tag,
        "weights": args.tags,
        "ensemble": "wbf",
        "wbf_iou": args.iou,
        "score_mode": args.score_mode,
        "consensus_bonus": args.consensus_bonus,
        "tta": any(per_model[i][names[0]].get("pred_scores") is not None for i in range(len(per_model))),
    })

    write_json(RESULTS_DIR / f"eval_{args.tag}.json", result)
    per_image = []
    for d in dets:
        dd = d.to_dict()
        keep = np.asarray(dd["pred_scores"]) >= 0.05
        order = np.argsort(-np.asarray(dd["pred_scores"]))[:100]
        keep_idx = [int(i) for i in order if dd["pred_scores"][i] >= 0.05]
        dd["pred_boxes"] = [dd["pred_boxes"][i] for i in keep_idx]
        dd["pred_classes"] = [dd["pred_classes"][i] for i in keep_idx]
        dd["pred_scores"] = [dd["pred_scores"][i] for i in keep_idx]
        per_image.append(dd)
    write_json(RESULTS_DIR / f"eval_{args.tag}_per_image.json", per_image)

    (RESULTS_DIR / f"eval_{args.tag}.md").write_text(results_table(result), encoding="utf-8")
    LOG.info("\n%s", results_table(result, digits=4))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
