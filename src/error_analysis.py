"""Error analysis: turn evaluation predictions into figures and findings.

Produces, for one evaluated model:
  * an annotated index of every test image with TP / FP / FN counts,
  * 3x3 annotated galleries of worst false positives, worst misses, best cases,
  * per-condition recall (night / crowded / small / occluded) per class,
  * a markdown write-up with auto-generated observations you can edit.

Usage
-----
    python -m src.error_analysis --tag finetuned
    python -m src.error_analysis --tag baseline --conf 0.25
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from .common import (
    GALLERY_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    RESULTS_DIR,
    active_classes,
    ensure_dir,
    load_config,
    setup_logger,
)
from .metrics import ImageDetections, match_image

LOG = setup_logger("errors")

COLOR_TP = (60, 180, 75)       # green
COLOR_FP = (40, 40, 220)       # red
COLOR_FN = (0, 90, 255)        # orange (visible on yellow rickshaws)
COLOR_GT = (235, 235, 235)     # near-white for matched GT
COLOR_TEXT = (255, 255, 255)


# --------------------------------------------------------------------------- #
# Annotation
# --------------------------------------------------------------------------- #
def _put(img: np.ndarray, text: str, x: int, y: int, color, scale: float = 0.5,
         thickness: int = 2) -> None:
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    y = max(y, th + 6)
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 6, y + base + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thickness, cv2.LINE_AA)


def _dashed_rect(img: np.ndarray, box, color, thickness: int = 2, dash: int = 16) -> None:
    x1, y1, x2, y2 = (int(v) for v in box)
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, thickness)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, thickness)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, thickness)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, thickness)


def annotate(d: ImageDetections, class_names: list[str], conf: float, iou: float,
             names: dict[int, str] | None = None) -> tuple[np.ndarray, dict]:
    img = cv2.imread(d.image)
    if img is None:
        raise FileNotFoundError(d.image)
    img = img.copy()
    names = names or {i: n for i, n in enumerate(class_names)}
    h, w = img.shape[:2]
    scale = float(np.clip(w / 1600.0, 0.55, 1.2))
    thick = max(2, int(round(w / 900)))

    keep = d.pred_scores >= conf
    pb, pc, ps = d.pred_boxes[keep], d.pred_classes[keep], d.pred_scores[keep]
    tp, matched, ious = match_image(d.gt_boxes, d.gt_classes, pb, pc, ps, iou)
    matched_gt = {int(matched[i]) for i in range(len(pb)) if tp[i]}

    # Matched GT: thin halo. Unmatched GT (false negative): dashed orange.
    min_label_w = max(48.0, 0.045 * w)
    for gi, (box, gc) in enumerate(zip(d.gt_boxes, d.gt_classes)):
        x1, y1, x2, y2 = (int(v) for v in box)
        if gi in matched_gt:
            cv2.rectangle(img, (x1, y1), (x2, y2), COLOR_GT, 1)
        else:
            _dashed_rect(img, box, COLOR_FN, thick)
            if (x2 - x1) >= min_label_w:
                _put(img, f"MISSED {class_names[int(gc)]}", x1 + 2, y1 - 8, COLOR_FN, scale, thick)

    for pi in np.argsort(-ps):
        x1, y1, x2, y2 = (int(v) for v in pb[pi])
        color = COLOR_TP if tp[pi] else COLOR_FP
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        # Label only boxes large enough to read after the 640px gallery resize.
        if (x2 - x1) >= min_label_w:
            label = f"{names.get(int(pc[pi]), str(int(pc[pi])))} {ps[pi]:.2f}"
            if tp[pi]:
                label += f" IoU{ious[pi]:.2f}"
            _put(img, label, x1, y1 - 8, color, scale, thick)

    stats = {
        "tp": int(tp.sum()),
        "fp": int((~tp).sum()),
        "fn": int(len(d.gt_boxes) - len(matched_gt)),
        "n_gt": len(d.gt_boxes),
    }
    return img, stats


def _resize(img: np.ndarray, width: int = 640) -> np.ndarray:
    h, w = img.shape[:2]
    scale = width / max(w, 1)
    return cv2.resize(img, (width, int(round(h * scale))), interpolation=cv2.INTER_AREA)


def montage(items: list[tuple[np.ndarray, str]], cols: int = 3, tile_w: int = 640) -> np.ndarray:
    if not items:
        return np.zeros((tile_w, tile_w, 3), np.uint8)
    tiles = []
    tile_h = None
    for img, caption in items:
        t = _resize(img, tile_w)
        tile_h = t.shape[0] if tile_h is None else max(tile_h, t.shape[0])
        t = cv2.copyMakeBorder(t, 0, 14, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        cv2.putText(t, caption, (6, t.shape[0] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    tile_h = max(t.shape[0] for t in tiles)
    padded = [cv2.copyMakeBorder(t, 0, tile_h - t.shape[0], 0, 0,
                                 cv2.BORDER_CONSTANT, value=(0, 0, 0)) for t in tiles]
    rows = []
    for r in range(0, len(padded), cols):
        row = padded[r:r + cols]
        while len(row) < cols:
            row.append(np.zeros_like(padded[0]))
        rows.append(cv2.hconcat(row))
    return cv2.vconcat(rows)


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
def _load(tag: str) -> tuple[dict, list[ImageDetections]]:
    import json

    summary_path = RESULTS_DIR / f"eval_{tag}.json"
    per_image_path = RESULTS_DIR / f"eval_{tag}_per_image.json"
    if not summary_path.exists() or not per_image_path.exists():
        raise SystemExit(
            f"Missing evaluation outputs for tag '{tag}'. Run src.evaluate first."
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = json.loads(per_image_path.read_text(encoding="utf-8"))
    return summary, [ImageDetections.from_dict(r) for r in rows]


def _per_condition(dets: list[ImageDetections], class_names: list[str],
                   conf: float, iou: float) -> dict:
    """Per-class recall in night / crowded / small / occluded subsets."""
    buckets: dict[str, dict[str, dict]] = defaultdict(dict)
    for d in dets:
        keep = d.pred_scores >= conf
        tp, matched, _ = match_image(d.gt_boxes, d.gt_classes, d.pred_boxes[keep],
                                     d.pred_classes[keep], d.pred_scores[keep], iou)
        matched_gt = {int(matched[i]) for i in range(len(tp)) if tp[i]}
        n_gt = len(d.gt_boxes)
        bright = float(d.meta.get("brightness", 128.0))
        occ = d.meta.get("occlusion") or [0.0] * n_gt

        names = ["all"]
        if bright < 60:
            names.append("night")
        if n_gt >= 8:
            names.append("crowded")
        if n_gt and np.any([(b[2] - b[0]) * (b[3] - b[1]) < 32 * 32 for b in d.gt_boxes]):
            names.append("small")
        if n_gt and max(occ) >= 0.3:
            names.append("occluded")

        for name in names:
            b = buckets[name].setdefault("__all__", {"tp": 0, "n": 0})
            b["tp"] += len(matched_gt)
            b["n"] += n_gt
            for gi, gc in enumerate(d.gt_classes):
                cname = class_names[int(gc)]
                cb = buckets[name].setdefault(cname, {"tp": 0, "n": 0})
                cb["tp"] += int(gi in matched_gt)
                cb["n"] += 1
    out = {}
    for bucket, per in buckets.items():
        out[bucket] = {
            name: {"tp": v["tp"], "n_gt": v["n"],
                   "recall": v["tp"] / v["n"] if v["n"] else None}
            for name, v in per.items()
        }
    return out


def analyze(tag: str, conf: float | None = None, iou: float | None = None,
            top_k: int = 9, limit: int | None = None) -> Path:
    cfg = load_config()
    ecfg = cfg.get("eval", {})
    class_names = list(cfg["classes"])
    active = set(active_classes(cfg))
    conf = float(conf if conf is not None else ecfg.get("conf", 0.25))
    iou = float(iou if iou is not None else ecfg.get("iou", 0.50))

    summary, dets = _load(tag)
    if limit:
        dets = dets[:limit]
    out_dir = ensure_dir(GALLERY_DIR / tag)
    fig_dir = ensure_dir(REPORTS_DIR / "figures")

    names = None
    if summary.get("baseline_coco"):
        names = {i: n for i, n in enumerate(class_names)}
        names[len(class_names)] = "other_vehicle"

    index_rows = []
    annotated: list[tuple[ImageDetections, dict, np.ndarray]] = []
    for d in dets:
        try:
            img, stats = annotate(d, class_names, conf, iou, names)
        except FileNotFoundError:
            LOG.warning("missing image, skipped: %s", d.image)
            continue
        annotated.append((d, stats, img))
        index_rows.append({
            "image": Path(d.image).name,
            "tp": stats["tp"], "fp": stats["fp"], "fn": stats["fn"],
            "n_gt": stats["n_gt"],
            "brightness": round(float(d.meta.get("brightness", 0)), 1),
        })

    if not annotated:
        raise SystemExit("No images could be annotated.")

    with open(out_dir / "error_index.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(index_rows[0].keys()))
        writer.writeheader()
        writer.writerows(index_rows)

    # --- Galleries -----------------------------------------------------------
    worst_fp = sorted(annotated, key=lambda a: (a[1]["fp"], -a[1]["tp"]), reverse=True)[:top_k]
    worst_fn = sorted(annotated, key=lambda a: (a[1]["fn"], -a[1]["n_gt"]), reverse=True)[:top_k]
    best = sorted(annotated, key=lambda a: (a[1]["tp"], -a[1]["fp"], -a[1]["fn"]), reverse=True)[:top_k]

    def gallery(items, name: str) -> Path:
        fig = montage([
            (img, f"{Path(d.image).name[:34]}  TP{d_['tp']} FP{d_['fp']} FN{d_['fn']}")
            for d, d_, img in items
        ])
        path = out_dir / f"{name}.jpg"
        cv2.imwrite(str(path), fig)
        return path

    fp_path = gallery(worst_fp, "gallery_false_positives")
    fn_path = gallery(worst_fn, "gallery_missed")
    ok_path = gallery(best, "gallery_correct")

    # --- Class confusion (top off-diagonal pairs) ----------------------------
    cm = np.array(summary.get("confusion_matrix", []))
    labels = summary.get("confusion_labels", class_names + ["background"])
    top_pairs = []
    if cm.size:
        k = min(len(class_names), cm.shape[0])
        for i in range(k):
            for j in range(k):
                if i != j and cm[i, j] > 0:
                    top_pairs.append((int(cm[i, j]), labels[i], labels[j]))
        top_pairs.sort(reverse=True)

    # --- Per-condition recall ------------------------------------------------
    conditions = _per_condition(dets, class_names, conf, iou)

    # --- Markdown ------------------------------------------------------------
    md: list[str] = []
    md.append(f"# Error analysis - `{tag}`\n")
    md.append(f"Operating point: conf >= {conf}, IoU >= {iou}. "
              f"Images: {summary['n_images']}. mAP@0.5: {summary['map50']:.3f}.\n")

    md.append("## Per-class results\n")
    md.append("| Class | AP@0.5 | P | R | F1 | GT | TP | FP | FN |\n|---|---|---|---|---|---|---|---|---|\n")
    for name, m in summary["per_class"].items():
        if name not in active:
            continue

        def f(v):
            return "n/a" if v is None else f"{v:.3f}"
        md.append(f"| {name} | {f(m['ap50'])} | {f(m['precision'])} | {f(m['recall'])} | "
                  f"{f(m['f1'])} | {m['n_gt']} | {m['tp']} | {m['fp']} | {m['fn']} |\n")

    md.append("\n## Where the model fails\n")
    md.append("\n| Condition | Images | GT boxes | Recall |\n|---|---|---|---|\n")
    for cond in ["all", "night", "crowded", "small", "occluded"]:
        if cond not in conditions:
            continue
        c = conditions[cond]["__all__"]
        n_img = sum(1 for d in dets if _in_condition(d, cond))
        md.append(f"| {cond} | {n_img} | {c['n_gt']} | {c['recall']:.3f} |\n")

    md.append("\n## Confusion between classes (top pairs)\n")
    if top_pairs:
        md.append("\n| Count | Ground truth | Predicted as |\n|---|---|---|\n")
        for count, gt, pred in top_pairs[:8]:
            md.append(f"| {count} | {gt} | {pred} |\n")
    else:
        md.append("\nNo off-diagonal confusions were recorded at this operating point.\n")

    md.append("\n## Figures\n")
    md.append(f"\n![False positives]({_rel(fp_path)})\n")
    md.append("*Figure: images with the most false positives. Red = wrong box, "
              "dashed yellow = missed ground truth.*\n")
    md.append(f"\n![Missed detections]({_rel(fn_path)})\n")
    md.append("*Figure: images with the most missed ground-truth vehicles.*\n")
    md.append(f"\n![Correct detections]({_rel(ok_path)})\n")
    md.append("*Figure: strongest correct detections.*\n")
    md.append(f"\n![Confusion matrix]({_rel(fig_dir / f'confusion_{tag}.png')})\n")
    md.append(f"\n![PR curve]({_rel(fig_dir / f'pr_curve_{tag}.png')})\n")

    md.append("\n## Observations to discuss in the report\n")
    md.extend(_observations(summary, conditions, dets, class_names))

    md.append("\n## Manual notes (fill in after reviewing the galleries)\n")
    md.append("- Rickshaw edge cases: ...\n- Night scenes: ...\n- Occlusion / crowding: ...\n"
              "- Small distant vehicles: ...\n- Label quality issues spotted: ...\n")

    path = out_dir / "error_analysis.md"
    path.write_text("".join(md), encoding="utf-8")
    copy_path = REPORTS_DIR / f"error_analysis_{tag}.md"
    copy_path.write_text("".join(md), encoding="utf-8")

    LOG.info("Galleries: %s", out_dir)
    LOG.info("Write-up: %s", copy_path)
    return copy_path


def _in_condition(d: ImageDetections, cond: str) -> bool:
    n_gt = len(d.gt_boxes)
    if cond == "all":
        return True
    if cond == "night":
        return float(d.meta.get("brightness", 128)) < 60
    if cond == "crowded":
        return n_gt >= 8
    if cond == "small":
        return any((b[2] - b[0]) * (b[3] - b[1]) < 32 * 32 for b in d.gt_boxes)
    if cond == "occluded":
        occ = d.meta.get("occlusion") or [0.0] * n_gt
        return bool(n_gt) and max(occ) >= 0.3
    return False


def _observations(summary: dict, conditions: dict, dets, class_names) -> list[str]:
    out = []
    per = summary["per_class"]
    ranked = sorted(
        [(n, m) for n, m in per.items() if m["ap50"] is not None], key=lambda kv: kv[1]["ap50"]
    )
    if ranked:
        worst_name, worst = ranked[0]
        out.append(
            f"- Weakest class: **{worst_name}** (AP@0.5 = {worst['ap50']:.3f}, "
            f"{worst['n_gt']} GT boxes). "
            + ("It has very few test instances, so the estimate is unstable.\n"
               if worst["n_gt"] < 20 else "Look at its FP/FN gallery before drawing conclusions.\n")
        )
    if "night" in conditions:
        day = conditions["all"]["__all__"]["recall"]
        night = conditions["night"]["__all__"]["recall"]
        out.append(f"- Night recall {night:.3f} vs overall {day:.3f}: "
                   f"drop of {day - night:+.3f}.\n")
    if "crowded" in conditions:
        allr = conditions["all"]["__all__"]["recall"]
        cr = conditions["crowded"]["__all__"]["recall"]
        out.append(f"- Crowded scenes (>=8 vehicles): recall {cr:.3f} vs {allr:.3f} overall.\n")
    if "occluded" in conditions:
        orr = conditions["occluded"]["__all__"]["recall"]
        allr = conditions["all"]["__all__"]["recall"]
        out.append(f"- Occluded objects (>=30% covered): recall {orr:.3f} vs {allr:.3f}.\n")
    if "small" in conditions:
        sr = conditions["small"]["__all__"]["recall"]
        out.append(f"- Recall on small objects (<32x32 px): {sr:.3f}.\n")
    fp = summary["fp"]
    fn = summary["fn"]
    if fp + fn:
        out.append(f"- Total errors at this operating point: {fp} false positives, "
                   f"{fn} misses ({fn / max(fn + summary['tp'], 1):.1%} miss rate).\n")
    return out


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", required=True, help="evaluation tag produced by src.evaluate")
    p.add_argument("--conf", type=float)
    p.add_argument("--iou", type=float)
    p.add_argument("--top-k", type=int, default=9)
    p.add_argument("--limit", type=int)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    analyze(a.tag, conf=a.conf, iou=a.iou, top_k=a.top_k, limit=a.limit)
