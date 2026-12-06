"""Qualitative + weak image-level check on the Karachi Transport (classification) dataset.

That dataset has **folders, not bounding boxes**. It therefore cannot produce
mAP and must never be used as detection training data. What it *can* do:

  * show detections on real Karachi scenes (qualitative domain check),
  * a weak presence check: in a folder labelled "Bus", does the model output at
    least one `bus` box? This is image-level, has no localisation credit, and is
    reported separately from mAP.

Augmented duplicates are removed with a dHash so the presence rate is not
inflated by near-identical copies.

Usage
-----
    python -m src.karachi_domain_check --weights models/combined_yolo26s_best.pt
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from .common import dhash, ensure_dir, hamming, load_config, setup_logger

LOG = setup_logger("karachi-check")

# folder -> our class, or None when our ontology has no equivalent
FOLDER_TO_CLASS = {
    "Bus": "bus",
    "Bike": "motorcycle",
    "Rickshaw": "rickshaw",
    "Car": None,     # cars are not in the project classes
}
COLORS = {"rickshaw": (0, 200, 255), "bus": (200, 0, 200),
          "motorcycle": (255, 80, 80), "others": (180, 180, 180)}


def unique_images(folder: Path, max_hamming: int = 6) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in exts)
    # The Karachi dataset ships 60 originals + 5 augmented copies per class
    # (orig_*, aug_1..5_*). Score only the originals; otherwise the presence rate
    # is an average over near-duplicate augmentations rather than independent images.
    originals = [p for p in files if p.name.lower().startswith("orig_")]
    if originals:
        files = originals
    kept: list[Path] = []
    hashes: list[int] = []
    for p in files:
        try:
            h = dhash(p, size=8)
        except Exception:
            continue
        if any(hamming(h, k) <= max_hamming for k in hashes):
            continue
        hashes.append(h)
        kept.append(p)
    return kept


def draw(img: np.ndarray, boxes, names, scale_label: float = 0.6) -> np.ndarray:
    out = img.copy()
    for xyxy, cls, score in boxes:
        x1, y1, x2, y2 = (int(v) for v in xyxy)
        name = names.get(int(cls), str(cls))
        color = COLORS.get(name, COLORS["others"])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{name} {score:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale_label, 2)
        cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 6, y1 + base), color, -1)
        cv2.putText(out, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    scale_label, (20, 20, 20), 2, cv2.LINE_AA)
    return out


def montage(tiles, cols=4, w=320):
    if not tiles:
        return np.zeros((240, w, 3), np.uint8)
    norm = []
    for t in tiles:
        h = int(t.shape[0] * w / t.shape[1])
        norm.append(cv2.resize(t, (w, h)))
    hh = max(t.shape[0] for t in norm)
    norm = [cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 0, cv2.BORDER_CONSTANT,
                               value=(0, 0, 0)) for t in norm]
    while len(norm) % cols:
        norm.append(np.zeros((hh, w, 3), np.uint8))
    return cv2.vconcat([cv2.hconcat(norm[i:i + cols]) for i in range(0, len(norm), cols)])


def run(weights: str, root: str, imgsz: int = 416, conf: float = 0.25,
        device: str | None = None, max_per_class: int = 16) -> Path:
    from ultralytics import YOLO

    cfg = load_config()
    out_dir = ensure_dir(Path("reports") / "karachi_check")
    model = YOLO(weights)
    names = {int(k): str(v) for k, v in (model.names or {}).items()}
    LOG.info("weights=%s classes=%s", weights, sorted(set(names.values())))

    stats: dict[str, dict] = {}
    rows: list[dict] = []
    sheets: dict[str, list[np.ndarray]] = defaultdict(list)

    for folder_name, expected in FOLDER_TO_CLASS.items():
        folder = Path(root) / folder_name
        if not folder.exists():
            continue
        images = unique_images(folder)
        LOG.info("%s: %d unique images (from %d files)", folder_name, len(images),
                 len(list(folder.rglob('*.*'))))
        if not images:
            continue

        results = model.predict([str(p) for p in images], imgsz=imgsz, conf=conf,
                                verbose=False, device=device, stream=False)
        hit = 0
        cls_hits: Counter = Counter()
        for path, res in zip(images, results):
            boxes = []
            if res.boxes is not None and len(res.boxes):
                xyxy = res.boxes.xyxy.detach().cpu().numpy()
                cls = res.boxes.cls.detach().cpu().numpy().astype(int)
                sc = res.boxes.conf.detach().cpu().numpy()
                boxes = list(zip(xyxy, cls, sc))
                for c in cls:
                    cls_hits[names.get(int(c), str(c))] += 1
            detected = {names.get(int(c), str(c)) for _, c, _ in boxes}
            found = expected is not None and expected in detected
            hit += int(found)
            rows.append({
                "folder": folder_name,
                "expected_class": expected or "",
                "image": path.name,
                "detected": "|".join(sorted(detected)),
                "expected_found": int(found),
            })
            if len(sheets[folder_name]) < max_per_class:
                img = cv2.imread(str(path))
                if img is not None:
                    sheets[folder_name].append(draw(img, boxes, names))

        stats[folder_name] = {
            "unique_images": len(images),
            "expected_class": expected,
            "found": hit,
            "presence_rate": hit / len(images),
            "detections": dict(cls_hits),
        }

    for folder_name, tiles in sheets.items():
        cv2.imwrite(str(out_dir / f"{folder_name}_detections.jpg"), montage(tiles))

    with open(out_dir / "presence.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["folder"])
        w.writeheader()
        w.writerows(rows)

    lines = [
        "# Karachi Transport dataset — qualitative domain check",
        "",
        f"Model: `{weights}`  |  imgsz {imgsz}  |  conf {conf}",
        "",
        "**This dataset has no bounding boxes.** It is a classification dataset",
        "(folders + augmented copies, 224x224). The numbers below are a *weak*",
        "image-level presence check, not mAP, and are not comparable to the",
        "detection results on IDD.",
        "",
        "| Folder | Our class | Unique images | Folder class found | Presence |",
        "|---|---|---:|---:|---:|",
    ]
    for folder, s in stats.items():
        lines.append(f"| {folder} | {s['expected_class'] or 'n/a (no equivalent)'} | "
                     f"{s['unique_images']} | {s['found']} | "
                     f"{s['presence_rate']:.1%} |")
    lines += [
        "",
        "## Why the rates are not accuracy",
        "",
        "- A hit only means *some box of the expected class exists anywhere in the image*.",
        "- No IoU / localisation is credited, and false positives are not penalised.",
        "- Crops are 224x224, heavily augmented (noise, rotation, colour), and often contain",
        "  several vehicles, so the folder label is not a complete description of the scene.",
        "- `Car` has **no equivalent** in the project classes, so it is not scored.",
        "  Forcing a non-equivalent source category into a project class would be wrong.",
        "",
        "## What this supports",
        "",
        "A qualitative claim only: the model, trained on South Asian proxy data, produces",
        "plausible rickshaw / bus / motorcycle boxes on real Karachi scenes.",
        "It does **not** justify a Karachi mAP or an accuracy claim.",
        "",
        "Contact sheets with detections: `reports/karachi_check/<Folder>_detections.jpg`.",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "summary.json").write_text(
        __import__("json").dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    LOG.info("summary: %s", out_dir / "README.md")
    for folder, s in stats.items():
        LOG.info("  %-10s presence %.1f%% (%d/%d)", folder, 100 * s["presence_rate"],
                 s["found"], s["unique_images"])
    return out_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--root", default="data/downloads/karachi")
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", default=None)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run(a.weights, a.root, a.imgsz, a.conf, a.device)
