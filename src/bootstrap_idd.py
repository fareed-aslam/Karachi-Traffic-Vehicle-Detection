"""Bootstrap a real, bounding-box-labelled dataset without any credentials.

Source: IDD (India Driving Dataset) detection annotations, HuggingFace mirror
``izzako/IDD_Detection_CPPE5``.  IDD is the closest public analogue to Karachi
mixed traffic that is freely downloadable, and it contains an ``autorickshaw``
class that maps directly onto our ``rickshaw`` class.

This is a *bootstrap / proxy* dataset. It exists so that the whole pipeline can
be built, debugged and demonstrated before the team's own Karachi footage is
annotated. Final reported numbers must come from the Karachi test split.

Usage
-----
    python -m src.bootstrap_idd --limit 1200
    python -m src.bootstrap_idd --limit 300 --splits validation   # quick test
    python -m src.bootstrap_idd --check                            # thumbnails only

Output: data/raw/idd/{images,labels}/ + source.yaml + manifest.csv
"""

from __future__ import annotations

import argparse
import io
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

from .common import RAW_DIR, ensure_dir, classes, load_config, setup_logger, write_yaml

LOG = setup_logger("bootstrap-idd")

HF_ROWS = "https://datasets-server.huggingface.co/rows"

DATASET_ID = "izzako/IDD_Detection_CPPE5"
DATASET_URL = "https://huggingface.co/datasets/izzako/IDD_Detection_CPPE5"
ORIGIN = (
    "IDD Detection (India Driving Dataset), IIIT Hyderabad. "
    "HuggingFace mirror izzako/IDD_Detection_CPPE5 (YOLO/CPPE-5 style boxes)."
)
CITATION = (
    "Varma et al., 'IDD: A Dataset for Exploring Problems of Autonomous Navigation "
    "in Unconstrained Environments', WACV 2019. https://idd.insaan.iiit.ac.in"
)

# Category order of the HF mirror. Do not reorder.
IDD_CATEGORIES = [
    "traffic sign", "motorcycle", "car", "rider", "person",
    "goods_vehicle", "autorickshaw", "vehicle fallback", "bus",
]

# Source-name -> canonical class. Only the three project classes are mapped;
# every other IDD category is dropped.
IDD_MAPPING: dict[str, str | None] = {
    "autorickshaw": "rickshaw",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "goods_vehicle": None,
    "car": None,
    "person": None,
    "rider": None,
    "traffic sign": None,
    "vehicle fallback": None,
}


# --------------------------------------------------------------------------- #
# HTTP helpers
# --------------------------------------------------------------------------- #
def _get(url: str, retries: int = 6, timeout: int = 90) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "karachi-dlp/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code == 429:
                wait = min(90, 5 * (2 ** attempt))  # 5, 10, 20, 40, 80, 90
                LOG.warning("HuggingFace rate limit (429); sleeping %ss (attempt %d/%d)",
                            wait, attempt + 1, retries)
                time.sleep(wait)
            else:
                time.sleep(1.5 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def fetch_rows(split: str, offset: int, length: int = 100) -> dict[str, Any]:
    query = urllib.parse.urlencode(
        {"dataset": DATASET_ID, "config": "default", "split": split,
         "offset": offset, "length": length}
    )
    return json.loads(_get(f"{HF_ROWS}?{query}"))


# --------------------------------------------------------------------------- #
# Conversion
# --------------------------------------------------------------------------- #
def row_to_yolo(row: dict, class_map: dict[str, int]) -> tuple[list[list[float]], dict[int, int]]:
    """Convert one HF row into YOLO rows. Returns (labels, per-class box counts)."""
    width = int(row["width"])
    height = int(row["height"])
    objects = row.get("objects") or {}
    cats = objects.get("category") or []
    boxes = objects.get("bbox") or []

    out: list[list[float]] = []
    counts: dict[int, int] = {}
    for cat_id, box in zip(cats, boxes):
        if cat_id is None or box is None or len(box) < 4:
            continue
        name = IDD_CATEGORIES[int(cat_id)]
        cls = class_map.get(name)
        if cls is None:
            continue
        x, y, w, h = (float(v) for v in box[:4])
        if w < 4 or h < 4:
            continue
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(width), x + w), min(float(height), y + h)
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        cx = (x1 + x2) / 2.0 / width
        cy = (y1 + y2) / 2.0 / height
        nw = (x2 - x1) / width
        nh = (y2 - y1) / height
        out.append([float(cls), cx, cy, nw, nh])
        counts[cls] = counts.get(cls, 0) + 1
    return out, counts


def _download_and_save(row: dict, image_path: Path, label_path: Path,
                       class_map: dict[str, int]) -> dict | None:
    labels, counts = row_to_yolo(row, class_map)
    if not labels:
        return None
    try:
        data = _get(row["image"]["src"], retries=3, timeout=120)
    except Exception as exc:  # network hiccup on one image must not kill the run
        LOG.debug("skip image %s: %s", row.get("image_id"), exc)
        return None

    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    # Strip EXIF-style orientation issues by trusting the decoded array, but keep
    # the annotation geometry from the dataset (it refers to the stored pixels).
    h, w = img.shape[:2]
    if (w, h) != (int(row["width"]), int(row["height"])):
        labels, counts = row_to_yolo(row, class_map)  # geometry unchanged, only sanity

    image_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        return None
    image_path.write_bytes(buf.tobytes())
    with open(label_path, "w", encoding="utf-8") as fh:
        for row_lbl in labels:
            fh.write(f"{int(row_lbl[0])} " + " ".join(f"{v:.6f}" for v in row_lbl[1:]) + "\n")
    return {"name": image_path.name, "counts": counts, "n": len(labels)}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def build(
    out_name: str = "idd",
    limit: int = 1200,
    splits: tuple[str, ...] = ("train", "validation"),
    negatives: float = 0.0,
    seed: int = 42,
) -> Path:
    cfg = load_config()
    class_names = classes(cfg)
    class_map_src = dict(IDD_MAPPING)
    class_map = {
        src: class_names.index(dst)
        for src, dst in class_map_src.items()
        if dst is not None
    }

    out_dir = RAW_DIR / out_name
    img_dir = ensure_dir(out_dir / "images")
    lbl_dir = ensure_dir(out_dir / "labels")
    rng = random.Random(seed)

    LOG.info("Downloading IDD bootstrap data -> %s", out_dir)
    LOG.info("Class map: %s", class_map)

    manifest: list[dict] = []
    per_split_budget = max(1, limit // len(splits))
    workers = 8

    for split in splits:
        first = fetch_rows(split, 0, 1)
        total = int(first.get("num_rows_total") or 0)
        LOG.info("split=%s rows=%d budget=%d", split, total, per_split_budget)

        picked: list[dict] = []
        # Stream pages; take target-class rows until budget, keep a few negatives.
        offset = 0
        pbar = tqdm(total=per_split_budget, desc=f"scan {split}", unit="img")
        while len(picked) < per_split_budget and offset < total:
            page = fetch_rows(split, offset, 100)
            rows = page.get("rows") or []
            if not rows:
                break
            for wrapped in rows:
                row = wrapped["row"]
                labels, counts = row_to_yolo(row, class_map)
                has_target = bool(labels)
                keep_negative = (not has_target) and (rng.random() < negatives)
                if has_target or keep_negative:
                    picked.append(row)
                    pbar.update(1)
                if len(picked) >= per_split_budget:
                    break
            offset += len(rows)
        pbar.close()

        LOG.info("downloading %d images for %s ...", len(picked), split)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {}
            for row in picked:
                name = f"{split}_{int(row['image_id']):07d}.jpg"
                futures[pool.submit(
                    _download_and_save, row,
                    img_dir / name, lbl_dir / name.replace(".jpg", ".txt"),
                    class_map,
                )] = name
            for fut in tqdm(as_completed(futures), total=len(futures),
                            desc=f"download {split}", unit="img"):
                name = futures[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    LOG.debug("failed %s: %s", name, exc)
                    continue
                if rec:
                    rec["split"] = split
                    rec["source"] = out_name
                    manifest.append(rec)

    if not manifest:
        raise SystemExit("No images downloaded - check your network connection.")

    # Manifest + provenance for prepare_dataset.py
    import csv

    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["name", "split", "source", "n", "counts"])
        writer.writeheader()
        for rec in manifest:
            writer.writerow({**rec, "counts": json.dumps(rec["counts"])})

    used_sources = [s for s, d in class_map_src.items() if d is not None]
    source_yaml = {
        "name": out_name,
        "origin": ORIGIN,
        "license": "Research use only; see the IDD terms of use.",
        "url": DATASET_URL,
        "citation": CITATION,
        "classes": [c for c in IDD_CATEGORIES],
        "mapping": {k: v for k, v in class_map_src.items()},
        # The label files already store canonical project class ids.
        "label_space": "canonical",
        "group_regex": r"^(?P<group>[^_]+_[^_]*)",
        "note": (
            "Proxy dataset for pipeline development. Indian roads, not Karachi. "
            "Do not report final project numbers on this data alone."
        ),
        "collected": time.strftime("%Y-%m-%d"),
    }
    write_yaml(out_dir / "source.yaml", source_yaml)

    counts: dict[str, int] = {}
    for rec in manifest:
        for cls, n in rec["counts"].items():
            counts[str(cls)] = counts.get(str(cls), 0) + n
    summary = {class_names[int(k)]: v for k, v in counts.items()}
    LOG.info("Done: %d images, %d boxes %s", len(manifest), sum(counts.values()), summary)
    LOG.info("Next: python -m src.prepare_dataset")
    return out_dir


def check(limit: int = 20) -> None:
    """Print a few rows without downloading anything (sanity check)."""
    page = fetch_rows("validation", 0, limit)
    print(f"rows returned: {len(page.get('rows', []))}, total: {page.get('num_rows_total')}")
    for wrapped in page["rows"][:5]:
        row = wrapped["row"]
        cats = [IDD_CATEGORIES[c] for c in row["objects"]["category"]]
        print(f"  image_id={row['image_id']} {row['width']}x{row['height']} "
              f"boxes={len(cats)} classes={sorted(set(cats))}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, default=1200, help="total images to download")
    p.add_argument("--out", default="idd", help="folder name under data/raw/")
    p.add_argument("--splits", nargs="+", default=["train", "validation"],
                   choices=["train", "validation"])
    p.add_argument("--negatives", type=float, default=0.0,
                   help="fraction of target-free images to keep as background examples")
    p.add_argument("--check", action="store_true", help="print sample rows and exit")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.check:
        check()
    else:
        build(
            out_name=args.out,
            limit=args.limit,
            splits=tuple(args.splits),
            negatives=args.negatives,
            seed=args.seed,
        )
