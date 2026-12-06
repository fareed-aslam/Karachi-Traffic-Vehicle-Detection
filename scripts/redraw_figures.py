"""Redraw PR and confusion figures from saved per-image predictions.

No inference: reads ``results/eval_<tag>_per_image.json`` and
``results/eval_<tag>.json`` and regenerates the two figures. Useful after the
class ontology changed or when figures need a consistent style.

Usage:
    python scripts/redraw_figures.py                     # every evaluated tag
    python scripts/redraw_figures.py --tags xl_yolo11l_768 ensemble_best
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import FIGURES_DIR, RESULTS_DIR, classes, load_config  # noqa: E402
from src.evaluate import plot_confusion, plot_pr_curves  # noqa: E402
from src.metrics import ImageDetections  # noqa: E402


def redraw(tag: str, class_names: list[str]) -> bool:
    p = RESULTS_DIR / f"eval_{tag}_per_image.json"
    s = RESULTS_DIR / f"eval_{tag}.json"
    if not p.exists() or not s.exists():
        print(f"skip {tag}: missing eval files")
        return False
    dets = [ImageDetections.from_dict(r) for r in json.loads(p.read_text(encoding="utf-8"))]
    summary = json.loads(s.read_text(encoding="utf-8"))
    plot_pr_curves(dets, class_names, FIGURES_DIR / f"pr_curve_{tag}.png", tag)
    cm = summary.get("confusion_matrix")
    labels = summary.get("confusion_labels")
    if cm and labels:
        plot_confusion(np.asarray(cm), labels, FIGURES_DIR / f"confusion_{tag}.png", tag,
                       row_labels=summary.get("confusion_row_labels"))
    print(f"redrew {tag}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=None)
    args = ap.parse_args()
    class_names = classes(load_config())
    tags = args.tags or sorted(
        p.name[len("eval_"):-len(".json")]
        for p in RESULTS_DIR.glob("eval_*.json")
        if not p.name.endswith("_per_image.json")
    )
    done = sum(redraw(tag, class_names) for tag in tags)
    print(f"{done} tag(s) redrawn")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
