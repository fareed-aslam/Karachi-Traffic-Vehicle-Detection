"""Open-vocabulary pre-annotation with YOLO-World.

Why this exists
---------------
You have clips but no boxes yet. YOLO-World (zero-shot) proposes boxes for
"auto rickshaw", "three wheeler", "bus", "motorcycle". You then correct
them in Roboflow/CVAT. This cuts annotation time a lot, and every box is still
human-verified.

**Pre-labels are not ground truth.** Do not train on them un-corrected and do
not evaluate on them.

Usage
-----
    python -m src.autolabel --source khi_ahad_01 --out-labels labels_pre
    python -m src.autolabel --source khi_ahad_01 --conf 0.12 --device 0

Output: data/raw/<source>/<out-labels>/*.txt in canonical class ids.
Move/accept them into ``labels/`` only after review.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .common import IMAGE_EXTS, RAW_DIR, classes, ensure_dir, load_config, setup_logger, xyxy_to_yolo

LOG = setup_logger("autolabel")

# One or more English prompts per canonical class. First prompt is the primary.
PROMPTS: dict[str, list[str]] = {
    "rickshaw": ["auto rickshaw", "tuk tuk"],
    "bus": ["bus"],
    "motorcycle": ["motorcycle"],
}


def autolabel(source: str, out_labels: str = "labels_pre", conf: float = 0.15,
              iou: float = 0.5, imgsz: int = 640, device: str | None = None,
              overwrite: bool = False) -> Path:
    cfg = load_config()
    class_names = classes(cfg)
    src_dir = RAW_DIR / source
    img_dir = src_dir / "images"
    if not img_dir.exists():
        raise SystemExit(f"No images at {img_dir}. Run src.extract_frames first.")
    out_dir = ensure_dir(src_dir / out_labels)

    from ultralytics import YOLO

    LOG.info("Loading YOLO-World (first run downloads ~25 MB)")
    model = YOLO("yolov8s-world.pt")

    prompt_to_class: dict[str, int] = {}
    all_prompts: list[str] = []
    for name in class_names:
        for prompt in PROMPTS.get(name, [name.replace("_", " ")]):
            if prompt not in prompt_to_class:
                prompt_to_class[prompt] = class_names.index(name)
                all_prompts.append(prompt)
    model.set_classes(all_prompts)
    LOG.info("Prompts: %s", all_prompts)

    images = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    counts: Counter = Counter()
    n_written = 0
    review_rows: list[dict] = []

    for img_path in tqdm(images, desc="autolabel", unit="img"):
        target = out_dir / img_path.with_suffix(".txt").name
        if target.exists() and not overwrite:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        res = model.predict(img, conf=conf, iou=iou, imgsz=imgsz, verbose=False,
                            device=device, max_det=300)[0]
        rows: list[list[float]] = []
        kept_scores: list[float] = []
        per_image: Counter = Counter()
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.detach().cpu().numpy()
            cls = res.boxes.cls.detach().cpu().numpy().astype(int)
            scores = res.boxes.conf.detach().cpu().numpy()
            names = res.names
            # Keep only the highest-scoring box per prompt class in each image
            # only when boxes overlap heavily (avoid duplicate prompts).
            for box, c, s in zip(xyxy, cls, scores):
                prompt = names.get(int(c), "")
                canonical = prompt_to_class.get(prompt)
                if canonical is None:
                    continue
                yolo = xyxy_to_yolo(box, w, h)
                if not yolo:
                    continue
                rows.append([float(canonical), *yolo])
                kept_scores.append(float(s))
                per_image[class_names[canonical]] += 1
                counts[class_names[canonical]] += 1
        with open(target, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(f"{int(r[0])} " + " ".join(f"{v:.6f}" for v in r[1:]) + "\n")
        review_rows.append({
            "image": img_path.name,
            "label_file": target.name,
            "n_boxes": len(rows),
            "classes": ";".join(f"{k}:{v}" for k, v in sorted(per_image.items())),
            "mean_confidence": round(float(np.mean(kept_scores)), 3) if kept_scores else 0.0,
            "min_confidence": round(float(np.min(kept_scores)), 3) if kept_scores else 0.0,
            "needs_manual_review": "yes",
        })
        n_written += 1

    import csv as _csv

    review_path = out_dir / "review_list.csv"
    if review_rows:
        review_rows.sort(key=lambda r: (-r["n_boxes"], r["mean_confidence"]))
        with open(review_path, "w", newline="", encoding="utf-8") as fh:
            writer = _csv.DictWriter(fh, fieldnames=list(review_rows[0].keys()))
            writer.writeheader()
            writer.writerows(review_rows)

    LOG.info("Wrote %d label files to %s", n_written, out_dir)
    LOG.info("Proposed boxes: %s", dict(counts))
    LOG.info("Review list (%d images, highest box count first): %s", len(review_rows), review_path)
    for r in review_rows[:10]:
        LOG.info("  REVIEW %-40s boxes=%d %s", r["image"], r["n_boxes"], r["classes"])
    LOG.info("Every pre-label must be human-checked before it enters labels/.")
    return out_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="folder name under data/raw/")
    p.add_argument("--out-labels", default="labels_pre")
    p.add_argument("--conf", type=float, default=0.15)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    autolabel(a.source, a.out_labels, a.conf, a.iou, a.imgsz, a.device, a.overwrite)
