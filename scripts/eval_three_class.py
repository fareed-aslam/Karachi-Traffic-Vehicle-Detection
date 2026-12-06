"""Evaluate only the three classes that have annotated data.

The trained heads still have 6 outputs; predictions for the other three classes
are dropped here so precision/recall describe the deployed 3-class system.

Usage:
    python scripts/eval_three_class.py --tags xl_yolo11l_768 ensemble_best
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import RESULTS_DIR, write_json  # noqa: E402
from src.metrics import ImageDetections, evaluate_detections, results_table  # noqa: E402

KEEP = {0: 0, 4: 1, 5: 2}  # rickshaw, bus, motorcycle
NAMES = ["rickshaw", "bus", "motorcycle"]


def convert(d: ImageDetections) -> ImageDetections:
    gt_mask = np.isin(d.gt_classes, list(KEEP))
    keep = np.isin(d.pred_classes, list(KEEP))
    gt_classes = np.array([KEEP[int(c)] for c in d.gt_classes[gt_mask]], np.int64)
    pred_classes = np.array([KEEP[int(c)] for c in d.pred_classes[keep]], np.int64)
    return ImageDetections(
        image=d.image, width=d.width, height=d.height,
        gt_boxes=d.gt_boxes[gt_mask], gt_classes=gt_classes,
        pred_boxes=d.pred_boxes[keep], pred_classes=pred_classes,
        pred_scores=d.pred_scores[keep], meta=d.meta,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["xl_yolo11l_768", "ensemble_best"])
    ap.add_argument("--bootstrap", type=int, default=300)
    args = ap.parse_args()

    for tag in args.tags:
        p = RESULTS_DIR / f"eval_{tag}_per_image.json"
        rows = json.loads(p.read_text(encoding="utf-8"))
        dets = [convert(ImageDetections.from_dict(r)) for r in rows]
        result = evaluate_detections(dets, NAMES, conf=0.25, iou=0.5,
                                     bootstrap=args.bootstrap, seed=42)
        result.update({"tag": f"{tag}_3cls", "weights": tag, "scope": "3 classes with data",
                       "tta": True})
        write_json(RESULTS_DIR / f"eval_{tag}_3cls.json", result)
        per = []
        for d in dets:
            dd = d.to_dict()
            order = np.argsort(-np.asarray(dd["pred_scores"]))[:100] if dd["pred_scores"] else []
            keep = [int(i) for i in order if dd["pred_scores"][i] >= 0.05]
            dd["pred_boxes"] = [dd["pred_boxes"][i] for i in keep]
            dd["pred_classes"] = [dd["pred_classes"][i] for i in keep]
            dd["pred_scores"] = [dd["pred_scores"][i] for i in keep]
            per.append(dd)
        write_json(RESULTS_DIR / f"eval_{tag}_3cls_per_image.json", per)
        print("\n" + "=" * 74)
        print(f"{tag} (3-class)")
        print(results_table(result, digits=4))
        ci = result.get("map50_ci95") or {}
        if ci:
            print(f"mAP@0.5 95% CI [{ci['low']:.4f}, {ci['high']:.4f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
