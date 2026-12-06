"""Visual + numeric inspection of a raw source BEFORE trusting its class map.

Task this solves: never map a class name blindly. This prints instance counts
per source class and writes one contact sheet per class, so a human can confirm
that "rickshaw" in a Bangladeshi dataset really is the vehicle you think it is.

Usage
-----
    python -m src.inspect_source --src data/raw/idd
    python -m src.inspect_source --src C:/Downloads/dhakaai --limit 200
    python -m src.inspect_source --src data/raw/idd --per-class 16

Output: reports/inspection/<name>/summary.md + class_<name>.jpg + overview.jpg
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from .common import REPORTS_DIR, classes, ensure_dir, load_config, load_yaml, read_yolo_labels, setup_logger
from .import_yolo import find_export_root, find_label, read_names

LOG = setup_logger("inspect")

COLORS = [(60, 180, 75), (0, 140, 255), (200, 80, 200), (0, 200, 255),
          (255, 120, 0), (120, 120, 255), (0, 255, 200)]


def _pairs(root: Path, limit: int | None) -> list[tuple[Path, Path | None]]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    imgs = sorted(p for p in root.rglob("*") if p.suffix.lower() in exts and p.is_file())
    if limit:
        imgs = imgs[:limit]
    return [(p, find_label(p)) for p in imgs]


def _draw(img: np.ndarray, rows: np.ndarray, names: list[str]) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    scale = float(np.clip(w / 900.0, 0.45, 1.1))
    for r in rows:
        cls = int(r[0])
        cx, cy, bw, bh = (float(v) for v in r[1:5])
        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)
        color = COLORS[cls % len(COLORS)]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = names[cls] if 0 <= cls < len(names) else f"id{cls}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 6, y1 + base), color, -1)
        cv2.putText(out, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (20, 20, 20), 2, cv2.LINE_AA)
    return out


def _tile(img: np.ndarray, width: int = 420) -> np.ndarray:
    h, w = img.shape[:2]
    s = width / max(w, 1)
    return cv2.resize(img, (width, int(h * s)), interpolation=cv2.INTER_AREA)


def _sheet(items: list[tuple[np.ndarray, str]], cols: int = 3) -> np.ndarray:
    if not items:
        return np.zeros((200, 420, 3), np.uint8)
    tiles = []
    for img, cap in items:
        t = _tile(img)
        t = cv2.copyMakeBorder(t, 0, 16, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        cv2.putText(t, cap[:60], (4, t.shape[0] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    hh = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 0, cv2.BORDER_CONSTANT,
                                value=(0, 0, 0)) for t in tiles]
    rows = []
    for i in range(0, len(tiles), cols):
        row = tiles[i:i + cols]
        while len(row) < cols:
            row.append(np.zeros_like(tiles[0]))
        rows.append(cv2.hconcat(row))
    return cv2.vconcat(rows)


def inspect(src: str | Path, limit: int | None = None, per_class: int = 12,
            max_images_per_class: int = 6) -> Path:
    root = Path(src)
    if not root.exists():
        raise SystemExit(f"Source not found: {root}")
    root, data_yaml = find_export_root(root)
    names = read_names(root, data_yaml)
    meta = {}
    if (root / "source.yaml").exists():
        meta = load_yaml(root / "source.yaml")
    label_space = str(meta.get("label_space", "source")).lower()
    if label_space == "canonical":
        # Labels already use the project class ids; show the project names.
        names = classes(load_config())
    else:
        names = names or [str(n) for n in meta.get("classes", [])]

    out_dir = ensure_dir(REPORTS_DIR / "inspection" / root.name)
    for stale in list(out_dir.glob("class_*.jpg")) + list(out_dir.glob("overview.jpg")):
        stale.unlink(missing_ok=True)
    pairs = _pairs(root, limit)
    LOG.info("Inspecting %d images under %s", len(pairs), root)

    inst = Counter()
    imgs_with = Counter()
    area_by_cls: dict[int, list[tuple[float, Path, np.ndarray]]] = defaultdict(list)
    missing = 0

    for img_path, lbl in pairs:
        if lbl is None or not lbl.exists():
            missing += 1
            continue
        rows = read_yolo_labels(lbl)
        if not len(rows):
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        for r in rows:
            inst[int(r[0])] += 1
        for c in set(int(r[0]) for r in rows):
            imgs_with[c] += 1
        # keep the best images per class (largest box of that class)
        for c in set(int(r[0]) for r in rows):
            sub = rows[rows[:, 0] == c]
            biggest = float(max(sub[:, 3] * sub[:, 4]))
            area_by_cls[c].append((biggest, img_path, img))

    # ---- contact sheets -----------------------------------------------------
    def safe(n: str) -> str:
        return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in n)

    for c, items in area_by_cls.items():
        items.sort(key=lambda x: -x[0])
        chosen = items[:min(per_class, max_images_per_class * 2)]
        tiles = []
        for _, path, img in chosen:
            lbl = find_label(path)
            rows = read_yolo_labels(lbl) if lbl else np.zeros((0, 5), np.float32)
            tiles.append((_draw(img, rows, names), path.name))
        if tiles:
            cv2.imwrite(str(out_dir / f"class_{c}_{safe(names[c] if c < len(names) else str(c))}.jpg"),
                        _sheet(tiles))

    overview = []
    for img_path, _ in pairs[:60]:
        img = cv2.imread(str(img_path))
        if img is not None:
            overview.append((img, img_path.name))
    if overview:
        cv2.imwrite(str(out_dir / "overview.jpg"), _sheet(overview, cols=4))

    # ---- summary ------------------------------------------------------------
    lines = [
        f"# Source inspection: `{root.name}`",
        "",
        f"- Path: `{root}`",
        f"- Images scanned: {len(pairs)} (missing labels: {missing})",
        f"- Declared classes: {names}",
    ]
    if meta:
        lines += [f"- Origin: {meta.get('origin', '')}",
                  f"- Licence: {meta.get('license', '')}",
                  f"- Declared mapping: {meta.get('mapping', {})}"]
    lines += ["", "## Instances per source class", "",
              "| id | source class | instances | images |", "|---:|---|---:|---:|"]
    for c in sorted(set(inst) | set(range(len(names)))):
        label = names[c] if c < len(names) else f"id{c}"
        lines.append(f"| {c} | {label} | {inst.get(c, 0)} | {imgs_with.get(c, 0)} |")
    lines += ["", "## Contact sheets", ""]
    for c in sorted(area_by_cls):
        label = names[c] if c < len(names) else f"id{c}"
        f = f"class_{c}_{safe(label)}.jpg"
        if (out_dir / f).exists():
            lines.append(f"- `{f}` - {label}")
    if overview:
        lines.append("- `overview.jpg` - random/best images with all boxes")
    lines += ["", "## Before mapping, confirm visually", "",
              "- Is `rickshaw` a **pedal cycle-rickshaw** or a **motorised auto-rickshaw**?",
              "  Karachi's rickshaw is motorised; cycle rickshaws must NOT be mapped to it.",
              "- Does the source have heavy-goods or flatbed categories that are *not* one of",
              "  the three project classes? Those must be dropped, not forced into a class.",
              "- Is `bus` a full bus/minibus, or a van?",
              ""]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # machine-readable counts
    with open(out_dir / "counts.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["class_id", "source_class", "instances", "images"])
        for c in sorted(set(inst) | set(range(len(names)))):
            w.writerow([c, names[c] if c < len(names) else f"id{c}", inst.get(c, 0), imgs_with.get(c, 0)])

    LOG.info("Summary: %s", out_dir / "summary.md")
    for c in sorted(inst):
        LOG.info("  %-24s %6d instances (%d images)", names[c] if c < len(names) else c,
                 inst[c], imgs_with[c])
    return out_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="raw source or unzipped export folder")
    p.add_argument("--limit", type=int, help="scan only the first N images")
    p.add_argument("--per-class", type=int, default=12)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    inspect(a.src, limit=a.limit, per_class=a.per_class)
