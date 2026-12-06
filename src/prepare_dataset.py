"""Merge raw annotation sources into one clean, leak-free YOLO dataset.

What this does
--------------
1. Discovers every ``data/raw/<source>/`` that has a ``source.yaml``.
2. Remaps each source's class names onto the six canonical project classes.
3. Validates and repairs boxes (clamps to image, drops degenerate boxes).
4. Removes near-duplicate images with a 64-bit dHash (Hamming <= threshold).
5. Splits 70/20/10 **by source clip group**, not by frame, so no near-identical
   frame from the same video lands in both train and test.
6. Writes ``data/processed/<project>/`` in Ultralytics layout plus a data.yaml,
   a machine-readable stats file and a dataset card for the report.

Usage
-----
    python -m src.prepare_dataset
    python -m src.prepare_dataset --clean --copy-mode copy
    python -m src.prepare_dataset --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from tqdm import tqdm

from . import classes as cls_mod
from .common import (
    IMAGE_EXTS,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RAW_DIR,
    REPORTS_DIR,
    RESULTS_DIR,
    clamp_yolo_box,
    classes,
    dhash,
    ensure_dir,
    file_sha1,
    hamming,
    load_config,
    load_yaml,
    setup_logger,
    write_json,
    write_yaml,
)

LOG = setup_logger("prepare")


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
@dataclass
class Record:
    image: Path
    labels: list[list[float]]          # [cls, cx, cy, w, h]
    source: str
    group: str
    width: int
    height: int
    brightness: float = 128.0
    blur: float = 0.0
    empty: bool = False

    @property
    def counts(self) -> Counter:
        return Counter(int(r[0]) for r in self.labels)


@dataclass
class SourceReport:
    name: str
    images: int = 0
    boxes: int = 0
    dropped_boxes: int = 0
    repaired_boxes: int = 0
    missing_labels: int = 0
    unreadable: int = 0
    per_class: Counter = field(default_factory=Counter)
    mapping: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def find_sources(include: Iterable[str] | None = None,
                 exclude: Iterable[str] | None = None) -> list[Path]:
    if not RAW_DIR.exists():
        return []
    found = []
    for p in sorted(RAW_DIR.iterdir()):
        if not p.is_dir() or not (p / "source.yaml").exists():
            continue
        if include and p.name not in set(include):
            continue
        if exclude and p.name in set(exclude):
            continue
        found.append(p)
    return found


def label_path_for(img: Path, source_dir: Path) -> Path:
    """Map images/... to labels/... matching Ultralytics convention."""
    rel = img.relative_to(source_dir)
    parts = list(rel.parts)
    # Replace an 'images' path component with 'labels' when present.
    if "images" in parts:
        parts[parts.index("images")] = "labels"
        rel = Path(*parts)
    return (source_dir / rel).with_suffix(".txt")


def group_for(img: Path, source_dir: Path, pattern: str | None) -> str:
    if not pattern:
        return img.stem
    m = re.match(pattern, img.stem)
    if m and "group" in m.groupdict():
        return m.group("group")
    return img.stem


def repair_labels(rows: np.ndarray, n_classes: int) -> tuple[list[list[float]], int, int]:
    """Clamp/validate integer-labelled YOLO rows. Returns (rows, kept, dropped)."""
    out: list[list[float]] = []
    dropped = 0
    for row in rows:
        if len(row) < 5:
            dropped += 1
            continue
        c = int(row[0])
        cx, cy, w, h = (float(v) for v in row[1:5])
        if not np.isfinite([cx, cy, w, h]).all():
            dropped += 1
            continue
        if c < 0 or c >= n_classes or w <= 0 or h <= 0:
            dropped += 1
            continue
        fixed = clamp_yolo_box(cx, cy, w, h)
        if fixed is None:
            dropped += 1
            continue
        out.append([float(c), *fixed])
    return out, len(out), dropped


def load_source(source_dir: Path, class_names: list[str],
                max_images: int | None = None) -> tuple[list[Record], SourceReport]:
    meta = load_yaml(source_dir / "source.yaml")
    name = meta.get("name", source_dir.name)
    src_classes = meta.get("classes") or []
    mapping = cls_mod.build_mapping(
        src_classes, explicit=meta.get("mapping"), strict=bool(meta.get("strict", True))
    )
    cls_mod.validate_targets(mapping)
    name_to_idx = {k: class_names.index(v) for k, v in mapping.items() if v is not None}

    # Remap source file class ids -> canonical ids. Most sources store ids that
    # index into meta['classes']; sources generated by our own scripts declare
    # ``label_space: canonical`` because their labels are already canonical.
    idx_to_canon: dict[int, int] = {}
    label_space = str(meta.get("label_space", "source")).lower()
    if label_space == "canonical":
        idx_to_canon = {i: i for i in range(len(class_names))}
        LOG.info("[%s] labels already canonical (no class remap)", name)
    else:
        for src_id, src_name in enumerate(src_classes):
            canon = mapping.get(src_name)
            if canon is not None:
                idx_to_canon[src_id] = class_names.index(canon)

    report = SourceReport(name=name, mapping={k: v for k, v in mapping.items()})
    pattern = meta.get("group_regex")
    images = [p for p in sorted((source_dir / "images").rglob("*"))
              if p.suffix.lower() in IMAGE_EXTS and p.is_file()]
    if max_images:
        images = images[:max_images]
    LOG.info("[%s] %d images, mapping %s", name, len(images), name_to_idx)

    records: list[Record] = []
    for img in tqdm(images, desc=f"load {name}", unit="img"):
        lbl = label_path_for(img, source_dir)
        if not lbl.exists():
            report.missing_labels += 1
        raw = _read_rows(lbl)
        rows: list[list[float]] = []
        dropped = 0
        for row in raw:
            src_cls = int(row[0])
            if src_cls not in idx_to_canon:
                dropped += 1
                continue
            fixed = clamp_yolo_box(*[float(v) for v in row[1:5]])
            if fixed is None:
                dropped += 1
                continue
            rows.append([float(idx_to_canon[src_cls]), *fixed])
        try:
            with open(img, "rb") as fh:
                pass
            im = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
            if im is None:
                raise ValueError("unreadable")
            h, w = im.shape[:2]
            brightness = float(im.mean())
            blur = float(cv2.Laplacian(im, cv2.CV_64F).var())
        except Exception:
            report.unreadable += 1
            continue

        report.images += 1
        report.boxes += len(rows)
        report.dropped_boxes += dropped
        for r in rows:
            report.per_class[class_names[int(r[0])]] += 1
        records.append(Record(
            image=img, labels=rows, source=name,
            group=group_for(img, source_dir, pattern),
            width=w, height=h, brightness=brightness, blur=blur, empty=not rows,
        ))
    LOG.info("[%s] kept %d images / %d boxes (dropped %d boxes, %d missing labels, %d unreadable)",
             name, report.images, report.boxes, report.dropped_boxes,
             report.missing_labels, report.unreadable)
    return records, report


def _read_rows(path: Path) -> np.ndarray:
    if not path.exists():
        return np.zeros((0, 5), np.float32)
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 5:
                try:
                    rows.append([float(v) for v in parts[:5]])
                except ValueError:
                    continue
    return np.asarray(rows, np.float32) if rows else np.zeros((0, 5), np.float32)


# --------------------------------------------------------------------------- #
# Dedupe
# --------------------------------------------------------------------------- #
def dedupe(records: list[Record], max_hamming: int) -> tuple[list[Record], list[dict]]:
    """Remove exact duplicates globally and near-duplicates *within a group*.

    Near-duplicate removal is deliberately group-local: splitting is already
    group-aware, so two similar frames from the same clip cannot leak across
    train/test. Removing them only stops one clip from dominating the counts.
    """
    kept: list[Record] = []
    removed: list[dict] = []
    seen_sha: set[str] = set()
    group_hashes: dict[str, list[tuple[int, int]]] = defaultdict(list)

    for rec in tqdm(records, desc="dedupe", unit="img"):
        try:
            sha = file_sha1(rec.image)
            h = dhash(rec.image, size=16)  # 256-bit dHash: robust to JPEG noise
        except Exception:
            removed.append({"image": str(rec.image), "reason": "hash_failed"})
            continue

        if sha in seen_sha:
            removed.append({"image": str(rec.image), "reason": "exact_duplicate"})
            continue
        seen_sha.add(sha)

        dup_of = None
        best = 10**9
        for prev_hash, prev_idx in group_hashes[rec.group]:
            d = hamming(h, prev_hash)
            if d <= max_hamming and d < best:
                best = d
                dup_of = prev_idx
        if dup_of is not None:
            removed.append({
                "image": str(rec.image), "reason": "near_duplicate",
                "of": str(kept[dup_of].image), "distance": int(best),
            })
            continue

        group_hashes[rec.group].append((h, len(kept)))
        kept.append(rec)

    LOG.info("Dedupe: kept %d, removed %d (%d exact, %d near)",
             len(kept), len(removed),
             sum(r["reason"] == "exact_duplicate" for r in removed),
             sum(r["reason"] == "near_duplicate" for r in removed))
    return kept, removed


def cap_backgrounds(records: list[Record], max_fraction: float) -> tuple[list[Record], int]:
    empty = [r for r in records if r.empty]
    if not records or len(empty) / len(records) <= max_fraction:
        return records, 0
    n_pos = len(records) - len(empty)
    keep_n = int(round(max_fraction / (1 - max_fraction) * n_pos))
    rng = random.Random(0)
    keep_empty = set(id(r) for r in rng.sample(empty, min(keep_n, len(empty))))
    out = [r for r in records if (not r.empty) or id(r) in keep_empty]
    dropped = len(records) - len(out)
    LOG.info("Background cap: kept %d of %d empty images (dropped %d total)",
             len(empty) - (dropped - 0), len(empty), dropped)
    return out, dropped


# --------------------------------------------------------------------------- #
# Split
# --------------------------------------------------------------------------- #
def _greedy_split(groups: dict[str, list[Record]], ratios: dict[str, float],
                  seed: int) -> dict[str, list[Record]]:
    names = list(ratios)
    total = sum(len(v) for v in groups.values())
    target = {k: ratios[k] * total for k in names}
    assigned = {k: 0 for k in names}
    out: dict[str, list[Record]] = {k: [] for k in names}

    items = list(groups.items())
    random.Random(seed).shuffle(items)
    items.sort(key=lambda kv: len(kv[1]), reverse=True)  # big groups first

    for _, members in items:
        # assign to the split furthest below its target
        best = max(names, key=lambda k: target[k] - assigned[k])
        out[best].extend(members)
        assigned[best] += len(members)

    # Guarantee a non-empty split even on tiny datasets.
    for k in names:
        if not out[k] and total >= len(names):
            donor = max(names, key=lambda x: len(out[x]))
            if len(out[donor]) > 1:
                moved = out[donor].pop()
                out[k].append(moved)
                LOG.warning("Rebalanced tiny split: moved 1 image %s -> %s", donor, k)
    return out


def split_groups(records: list[Record], ratios: dict[str, float], seed: int,
                 forced_test_groups: set[str] | None = None) -> dict[str, list[Record]]:
    """Group-aware split. ``forced_test_groups`` pins an existing test set.

    Pinning is what makes experiments B (IDD only) and C (combined) comparable:
    both are evaluated on exactly the same source groups.
    """
    forced = set(forced_test_groups or [])
    if forced:
        test = [r for r in records if r.group in forced]
        rest = [r for r in records if r.group not in forced]
        if not test:
            LOG.warning("None of the %d pinned test groups exist in this dataset; "
                        "falling back to a fresh split.", len(forced))
            forced = set()
        else:
            tw, vw = ratios.get("train", 0.7), ratios.get("val", 0.2)
            denom = max(tw + vw, 1e-9)
            groups: dict[str, list[Record]] = defaultdict(list)
            for r in rest:
                groups[r.group].append(r)
            sub = _greedy_split(groups, {"train": tw / denom, "val": vw / denom}, seed)
            LOG.info("Pinned test set: %d groups, %d images", len(forced), len(test))
            return {"train": sub["train"], "val": sub["val"], "test": test}

    groups: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        groups[r.group].append(r)
    return _greedy_split(groups, ratios, seed)


def load_test_groups(manifest_path: Path) -> set[str]:
    """Read the group ids assigned to test in a previous split_manifest.csv."""
    import csv

    groups: set[str] = set()
    with open(manifest_path, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("split") == "test":
                groups.add(row["group"])
    LOG.info("Loaded %d pinned test groups from %s", len(groups), manifest_path)
    return groups


def drop_test_leakage(splits: dict[str, list[Record]], max_hamming: int = 4) -> tuple[dict, int]:
    """Remove train/val images that are near-duplicates of any test image.

    Necessary when adding more frames from the same source pool: a new image can
    be a near-duplicate of a pinned test frame even though its group is new.
    """
    test = splits.get("test", [])
    if not test:
        return splits, 0
    LOG.info("Leakage guard: hashing %d test images...", len(test))
    test_hashes = [dhash(r.image, size=16) for r in test]
    removed = 0
    for split in ("train", "val"):
        kept: list[Record] = []
        for r in splits[split]:
            h = dhash(r.image, size=16)
            if any(hamming(h, t) <= max_hamming for t in test_hashes):
                removed += 1
                continue
            kept.append(r)
        splits[split] = kept
    LOG.info("Leakage guard: dropped %d train/val images close to a test frame", removed)
    return splits, removed


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def _place(src: Path, dst: Path, mode: str) -> None:
    ensure_dir(dst.parent)
    if dst.exists():
        return
    if mode == "symlink":
        try:
            os.symlink(src, dst)
            return
        except OSError:
            pass
    if mode in ("hardlink", "symlink"):
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def export_split(records: list[Record], split: str, out_root: Path,
                 class_names: list[str], mode: str) -> list[dict]:
    rows: list[dict] = []
    for rec in tqdm(records, desc=f"export {split}", unit="img"):
        safe_name = f"{rec.source}__{rec.image.name}"
        dst_img = out_root / "images" / split / safe_name
        dst_lbl = out_root / "labels" / split / Path(safe_name).with_suffix(".txt").name
        _place(rec.image, dst_img, mode)
        ensure_dir(dst_lbl.parent)
        with open(dst_lbl, "w", encoding="utf-8") as fh:
            for row in rec.labels:
                fh.write(f"{int(row[0])} " + " ".join(f"{v:.6f}" for v in row[1:]) + "\n")
        counts = Counter(int(r[0]) for r in rec.labels)
        rows.append({
            "image": f"images/{split}/{safe_name}",
            "label": f"labels/{split}/{dst_lbl.name}",
            "source": rec.source,
            "group": rec.group,
            "split": split,
            "width": rec.width,
            "height": rec.height,
            "brightness": round(rec.brightness, 2),
            "blur": round(rec.blur, 2),
            "n_boxes": len(rec.labels),
            "classes": json.dumps({class_names[k]: v for k, v in sorted(counts.items())}),
        })
    return rows


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def summarize(splits: dict[str, list[Record]], class_names: list[str],
              sources: list[SourceReport], extra: dict) -> dict:
    stats: dict = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "classes": class_names,
        "splits": {},
        "sources": [{
            "name": s.name, "images": s.images, "boxes": s.boxes,
            "dropped_boxes": s.dropped_boxes, "missing_labels": s.missing_labels,
            "unreadable": s.unreadable, "per_class": dict(s.per_class),
            "mapping": s.mapping,
        } for s in sources],
        **extra,
    }
    for split, records in splits.items():
        per_class = Counter()
        n_boxes = 0
        empty = 0
        for r in records:
            per_class.update(r.counts)
            n_boxes += len(r.labels)
            empty += int(r.empty)
        stats["splits"][split] = {
            "images": len(records),
            "boxes": n_boxes,
            "empty_images": empty,
            "boxes_per_image": round(n_boxes / max(len(records), 1), 3),
            "per_class": {name: per_class.get(i, 0) for i, name in enumerate(class_names)},
            "brightness_mean": round(statistics.fmean([r.brightness for r in records]), 2) if records else 0,
        }
    stats["total_images"] = sum(s["images"] for s in stats["splits"].values())
    stats["total_boxes"] = sum(s["boxes"] for s in stats["splits"].values())
    return stats


def write_dataset_card(stats: dict, out_root: Path, cfg: dict) -> Path:
    names = stats["classes"]
    total = stats["total_images"] or 1
    lines = [
        "# Dataset Card - Karachi Local Vehicle Detection",
        "",
        f"Generated: {stats['created']}",
        "",
        "## Summary",
        "",
        "| Split | Images | Share | Boxes | Boxes/img | Background imgs |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split, s in stats["splits"].items():
        lines.append(
            f"| {split} | {s['images']} | {s['images']/total:.1%} | {s['boxes']} | "
            f"{s['boxes_per_image']:.2f} | {s['empty_images']} |"
        )
    lines += [
        f"| **total** | **{stats['total_images']}** | 100% | **{stats['total_boxes']}** | "
        f"{stats['total_boxes']/total:.2f} | "
        f"{sum(s['empty_images'] for s in stats['splits'].values())} |",
        "",
        "## Instances per class",
        "",
        "| Class | " + " | ".join(stats["splits"]) + " | total |",
        "|---|" + "---:|" * (len(stats["splits"]) + 1),
    ]
    for name in names:
        vals = [stats["splits"][s]["per_class"][name] for s in stats["splits"]]
        lines.append(f"| {name} | " + " | ".join(str(v) for v in vals) + f" | {sum(vals)} |")
    lines += [
        "",
        "## Sources",
        "",
        "| Source | Images | Boxes | Dropped boxes | Mapping |",
        "|---|---:|---:|---:|---|",
    ]
    for s in stats["sources"]:
        mapping = ", ".join(f"{k}->{v}" for k, v in s["mapping"].items() if v) or "-"
        lines.append(f"| {s['name']} | {s['images']} | {s['boxes']} | {s['dropped_boxes']} | {mapping} |")
    lines += [
        "",
        "## Composition and provenance",
        "",
        "- Annotation protocol: see `docs/ANNOTATION_GUIDE.md`.",
        "- Public/proxy sources are listed above; they are not Karachi footage.",
        f"- Near-duplicate frames removed: {stats.get('duplicates_removed', 0)}.",
        f"- Split policy: {stats.get('split_policy', 'grouped 70/20/10')}.",
        "",
        "## Known limitations",
        "",
        "- Proxy/public data is not Karachi-specific; it is used only to bootstrap the pipeline.",
        "- Class coverage is uneven (see table above). Classes with <50 training instances",
        "  cannot be expected to reach reliable AP; collect more of them.",
        "- Night, rain and heavy-occlusion scenes are under-represented by construction.",
        "",
        "## Ethical use",
        "",
        "No faces or number plates are intended to be identifiable in the released data.",
        "Do not use this dataset for surveillance of individuals or for enforcement decisions.",
        "Model outputs are probabilistic and must be human-reviewed.",
    ]
    path = out_root / "DATASET_CARD.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ensure_dir(REPORTS_DIR)
    (REPORTS_DIR / "DATASET_CARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def prepare(
    clean: bool = False,
    copy_mode: str = "hardlink",
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    max_per_source: int | None = None,
    dry_run: bool = False,
    name: str | None = None,
    test_groups_from: str | None = None,
    holdout_sources: list[str] | None = None,
    guard_test_leakage: bool = False,
) -> Path:
    cfg = load_config()
    class_names = classes(cfg)
    split_cfg = cfg.get("split", {})
    ratios = {
        "train": float(split_cfg.get("train", 0.70)),
        "val": float(split_cfg.get("val", 0.20)),
        "test": float(split_cfg.get("test", 0.10)),
    }
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise SystemExit(f"Split ratios must sum to 1.0, got {ratios}")
    seed = int(split_cfg.get("seed", 42))
    max_hamming = int(split_cfg.get("dedupe_hamming", 6))
    max_empty = float(split_cfg.get("max_empty_fraction", 0.15))

    forced_groups: set[str] | None = None
    if test_groups_from:
        manifest = Path(test_groups_from)
        if not manifest.is_absolute():
            manifest = PROJECT_ROOT / manifest
        if not manifest.exists():
            raise SystemExit(f"--test-groups-from not found: {manifest}")
        forced_groups = load_test_groups(manifest)

    src_dirs = find_sources(include, exclude)
    if not src_dirs:
        raise SystemExit(
            "No sources found under data/raw/.\n"
            "Run: python -m src.bootstrap_idd --limit 1200\n"
            "or add your own data/raw/<name>/{images,labels,source.yaml}."
        )
    LOG.info("Sources: %s", ", ".join(p.name for p in src_dirs))

    records: list[Record] = []
    reports: list[SourceReport] = []
    for src in src_dirs:
        recs, rep = load_source(src, class_names, max_images=max_per_source)
        records.extend(recs)
        reports.append(rep)

    records, duplicates = dedupe(records, max_hamming)
    records, capped = cap_backgrounds(records, max_empty)

    if holdout_sources:
        held = {r.group for r in records if r.source in set(holdout_sources)}
        missing_src = set(holdout_sources) - {r.source for r in records}
        if missing_src:
            LOG.warning("Holdout sources not present: %s", sorted(missing_src))
        forced_groups = set(forced_groups or set()) | held
        LOG.info("Holding out %d groups from %s as test", len(held), holdout_sources)

    if dry_run:
        splits = split_groups(records, ratios, seed, forced_groups)
        stats = summarize(splits, class_names, reports, {
            "duplicates_removed": len(duplicates), "background_capped": capped,
            "split_policy": f"grouped {ratios['train']:.0%}/{ratios['val']:.0%}/{ratios['test']:.0%}"
                            + (", pinned test groups" if forced_groups else ""),
        })
        print(json.dumps(stats["splits"], indent=2))
        return Path("(dry run)")

    out_root = PROCESSED_DIR / (name or cfg["project"]["name"])
    if clean and out_root.exists():
        LOG.warning("Removing existing %s", out_root)
        shutil.rmtree(out_root)
    ensure_dir(out_root)

    splits = split_groups(records, ratios, seed, forced_groups)
    leaked = 0
    if guard_test_leakage:
        splits, leaked = drop_test_leakage(splits, max_hamming=4)
    manifest: list[dict] = []
    for split, recs in splits.items():
        manifest.extend(export_split(recs, split, out_root, class_names, copy_mode))

    with open(out_root / "split_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(manifest[0].keys()))
        writer.writeheader()
        writer.writerows(manifest)

    data_yaml = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(class_names),
        "names": class_names,
    }
    write_yaml(out_root / "data.yaml", data_yaml)

    stats = summarize(splits, class_names, reports, {
        "duplicates_removed": len(duplicates),
        "background_capped": capped,
        "leakage_removed": leaked,
        "split_policy": (
            f"grouped {ratios['train']:.0%}/{ratios['val']:.0%}/{ratios['test']:.0%}, "
            f"dedupe hamming<={max_hamming}, seed={seed}"
            + (", pinned test groups from " + str(test_groups_from) if forced_groups else "")
        ),
        "data_yaml": str((out_root / "data.yaml").resolve()),
    })
    write_json(out_root / "dataset_stats.json", stats)
    write_json(REPORTS_DIR / "dataset_stats.json", stats)
    write_json(RESULTS_DIR / "dataset_stats.json", stats)
    write_dataset_card(stats, out_root, cfg)

    LOG.info("Dataset ready: %s", out_root)
    for split, s in stats["splits"].items():
        LOG.info("  %-5s %4d images %5d boxes  %s", split, s["images"], s["boxes"],
                 {k: v for k, v in s["per_class"].items() if v})
    missing = [n for n in class_names if stats["splits"]["train"]["per_class"][n] == 0]
    if missing:
        LOG.warning("No training instances for: %s -- collect/annotate these before the final run.",
                    ", ".join(missing))
    return out_root


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clean", action="store_true", help="delete the processed dataset first")
    p.add_argument("--copy-mode", default="hardlink", choices=["hardlink", "copy", "symlink"])
    p.add_argument("--include", nargs="+", help="only these source folder names")
    p.add_argument("--exclude", nargs="+", help="skip these source folder names")
    p.add_argument("--max-per-source", type=int, help="cap images per source (debugging)")
    p.add_argument("--dry-run", action="store_true", help="print split stats, write nothing")
    p.add_argument("--name", default=None, help="output folder name under data/processed/")
    p.add_argument("--test-groups-from", default=None,
                   help="split_manifest.csv from another build; pin its test groups")
    p.add_argument("--holdout-sources", nargs="+", default=None,
                   help="put every group of these sources into the test split (OOD test)")
    p.add_argument("--guard-test-leakage", action="store_true",
                   help="drop train/val images that are near-duplicates of a test image")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    prepare(clean=a.clean, copy_mode=a.copy_mode, include=a.include,
            exclude=a.exclude, max_per_source=a.max_per_source,
            dry_run=a.dry_run, name=a.name, test_groups_from=a.test_groups_from,
            holdout_sources=a.holdout_sources,
            guard_test_leakage=a.guard_test_leakage)
