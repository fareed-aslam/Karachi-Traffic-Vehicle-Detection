"""Compare a COCO baseline with the fine-tuned model and quantify the gain.

Produces the central table of the project: per-class AP before/after fine-tuning,
overall metrics, and a **paired image-level bootstrap** confidence interval for
the mAP@0.5 improvement (same resampled images scored by both models).

Usage
-----
    python -m src.compare --baseline baseline --finetuned finetuned
    python -m src.compare --baseline baseline --finetuned yolo11n_e80 --bootstrap 500
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .common import (
    FIGURES_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    RESULTS_DIR,
    active_classes,
    ensure_dir,
    load_config,
    setup_logger,
    write_json,
)
from .metrics import ImageDetections, mean_average_precision

LOG = setup_logger("compare")


def _load(tag: str) -> tuple[dict, list[ImageDetections]]:
    s_path = RESULTS_DIR / f"eval_{tag}.json"
    p_path = RESULTS_DIR / f"eval_{tag}_per_image.json"
    if not s_path.exists() or not p_path.exists():
        raise SystemExit(f"Missing evaluation for tag '{tag}'. Run src.evaluate first.")
    summary = json.loads(s_path.read_text(encoding="utf-8"))
    dets = [ImageDetections.from_dict(r) for r in json.loads(p_path.read_text(encoding="utf-8"))]
    return summary, dets


def paired_bootstrap(a: list[ImageDetections], b: list[ImageDetections],
                     n_classes: int, n_resamples: int = 300, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(a)
    deltas = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        ma = mean_average_precision([a[j] for j in idx], n_classes, 0.5)
        mb = mean_average_precision([b[j] for j in idx], n_classes, 0.5)
        deltas[i] = mb - ma
        if (i + 1) % 50 == 0:
            LOG.info("bootstrap %d/%d", i + 1, n_resamples)
    return {
        "delta_mean": float(deltas.mean()),
        "ci_low": float(np.quantile(deltas, 0.025)),
        "ci_high": float(np.quantile(deltas, 0.975)),
        "p_not_better": float((np.sum(deltas <= 0) + 1) / (len(deltas) + 1)),
        "n_resamples": int(n_resamples),
        "n_images": int(n),
    }


def _delta(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return b - a


def compare(baseline_tag: str, finetuned_tag: str, bootstrap: int = 300) -> Path:
    cfg = load_config()
    class_names = active_classes(cfg)
    # Metrics index predictions by the dataset label ids, so the metric needs the
    # full slot count even though only the active classes are reported.
    K = len(cfg["classes"])

    base, base_dets = _load(baseline_tag)
    fine, fine_dets = _load(finetuned_tag)

    # Align images by filename so the paired bootstrap is truly paired.
    base_by = {Path(d.image).name: d for d in base_dets}
    fine_by = {Path(d.image).name: d for d in fine_dets}
    common = [name for name in fine_by if name in base_by]
    if len(common) != len(fine_by) or len(common) != len(base_by):
        LOG.warning("Image sets differ (baseline %d, fine-tuned %d, common %d); "
                    "using the common files.", len(base_dets), len(fine_dets), len(common))
    base_dets = [base_by[n] for n in common]
    fine_dets = [fine_by[n] for n in common]

    result: dict[str, Any] = {
        "baseline_tag": baseline_tag,
        "finetuned_tag": finetuned_tag,
        "n_images": len(common),
        "overall": {},
        "per_class": {},
        "coverage": {
            "baseline": base.get("coverage", {}),
            "finetuned": fine.get("coverage", {}),
        },
    }

    for key, label in [("map50", "mAP@0.5"), ("map50_95", "mAP@0.5:0.95"),
                       ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]:
        a, b = base.get(key), fine.get(key)
        result["overall"][key] = {
            "label": label, "baseline": a, "finetuned": b, "delta": _delta(a, b),
            "relative": (b - a) / a if a else None,
        }

    for name in class_names:
        bm = base["per_class"].get(name, {})
        fm = fine["per_class"].get(name, {})
        row = {"n_gt": fm.get("n_gt", bm.get("n_gt", 0))}
        for key in ("ap50", "ap50_95", "precision", "recall", "f1"):
            a, b = bm.get(key), fm.get(key)
            row[key] = {"baseline": a, "finetuned": b, "delta": _delta(a, b)}
        result["per_class"][name] = row

    if bootstrap > 0 and common:
        LOG.info("Paired bootstrap over %d images (%d resamples)...", len(common), bootstrap)
        result["paired_bootstrap"] = paired_bootstrap(
            base_dets, fine_dets, K, n_resamples=bootstrap,
            seed=int(cfg["split"].get("seed", 42)),
        )

    # ---- Markdown -----------------------------------------------------------
    md = [f"# Baseline vs fine-tuned: `{finetuned_tag}` against `{baseline_tag}`\n\n"]
    md.append(f"Test images compared: **{len(common)}**\n\n## Overall\n\n")
    md.append("| Metric | Baseline | Fine-tuned | Delta | Relative |\n|---|---:|---:|---:|---:|\n")
    for key in ("map50", "map50_95", "precision", "recall", "f1"):
        m = result["overall"][key]
        if m["baseline"] is None or m["finetuned"] is None:
            continue
        rel = f"{m['relative']:+.1%}" if m["relative"] is not None else "n/a"
        md.append(f"| {m['label']} | {m['baseline']:.4f} | {m['finetuned']:.4f} | "
                  f"{m['delta']:+.4f} | {rel} |\n")

    md.append("\n## Per class (AP@0.5)\n\n")
    md.append("| Class | GT boxes | Baseline | Fine-tuned | Delta |\n|---|---:|---:|---:|---:|\n")
    for name in class_names:
        r = result["per_class"][name]
        a, b = r["ap50"]["baseline"], r["ap50"]["finetuned"]
        if a is None and b is None:
            md.append(f"| {name} | {r['n_gt']} | n/a | n/a | n/a |\n")
            continue
        a_s = "n/a" if a is None else f"{a:.4f}"
        b_s = "n/a" if b is None else f"{b:.4f}"
        d_s = "n/a" if (a is None or b is None) else f"{b - a:+.4f}"
        md.append(f"| {name} | {r['n_gt']} | {a_s} | {b_s} | {d_s} |\n")

    cov = result["coverage"]
    md.append("\n## Does the baseline even see local vehicles?\n\n")
    md.append("Class-agnostic coverage = share of GT boxes that receive *any* vehicle "
              "box with IoU >= 0.5, regardless of the predicted label.\n\n")
    md.append("| Model | GT covered | GT total | Coverage |\n|---|---:|---:|---:|\n")
    for key, s in [("baseline", cov["baseline"]), ("finetuned", cov["finetuned"])]:
        if not s:
            continue
        md.append(f"| {key} | {s.get('covered', 0)} | {s.get('n_gt', 0)} | "
                  f"{s.get('recall', 0):.3f} |\n")

    if result.get("paired_bootstrap"):
        pb = result["paired_bootstrap"]
        md.append("\n## Is the improvement real?\n\n")
        md.append(
            f"Paired image-level bootstrap ({pb['n_resamples']} resamples, "
            f"{pb['n_images']} images): mAP@0.5 gain = **{pb['delta_mean']:+.4f}** "
            f"(95% CI [{pb['ci_low']:+.4f}, {pb['ci_high']:+.4f}]), "
            f"P(gain <= 0) = {pb['p_not_better']:.4f}.\n"
        )
        if pb["ci_low"] > 0:
            md.append("\nThe 95% CI excludes zero and is positive: the fine-tuned model is "
                      "reliably better on this test set.\n")
        elif pb["ci_high"] < 0:
            md.append("\nThe 95% CI excludes zero and is negative: the fine-tuned model is "
                      "reliably **worse** at this training budget. Check under-training, "
                      "class imbalance and label errors before drawing conclusions.\n")
        else:
            md.append("\nThe CI includes zero: with this test set the gain is not statistically "
                      "separated from noise. Collect more test images.\n")

    md.append(f"\n![Per-class AP comparison]({_rel(FIGURES_DIR / f'comparison_{baseline_tag}_{finetuned_tag}.png')})\n")

    ensure_dir(REPORTS_DIR)
    out_md = REPORTS_DIR / f"comparison_{baseline_tag}_{finetuned_tag}.md"
    out_md.write_text("".join(md), encoding="utf-8")
    write_json(RESULTS_DIR / f"comparison_{baseline_tag}_{finetuned_tag}.json", result)
    plot_comparison(result, class_names, FIGURES_DIR / f"comparison_{baseline_tag}_{finetuned_tag}.png")

    LOG.info("Comparison written to %s", out_md)
    print("".join(md))
    return out_md


def plot_comparison(result: dict, class_names: list[str], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [c.replace("_", "\n") for c in class_names]
    a = [result["per_class"][c]["ap50"]["baseline"] or 0 for c in class_names]
    b = [result["per_class"][c]["ap50"]["finetuned"] or 0 for c in class_names]
    x = np.arange(len(class_names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - w / 2, a, w, label="COCO baseline", color="#9aa5b1")
    ax.bar(x + w / 2, b, w, label="Fine-tuned", color="#2f80ed")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("AP@0.5")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    ax.set_title("Per-class AP@0.5: COCO baseline vs fine-tuned YOLO")
    fig.tight_layout()
    ensure_dir(out.parent)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline", default="baseline", help="evaluation tag of the COCO baseline")
    p.add_argument("--finetuned", default="finetuned", help="evaluation tag of the fine-tuned model")
    p.add_argument("--bootstrap", type=int, default=300)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    compare(a.baseline, a.finetuned, bootstrap=a.bootstrap)
