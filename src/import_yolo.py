"""Import a YOLO-format export from Roboflow, CVAT or Label Studio.

Roboflow "YOLOv8/YOLO11" exports and CVAT "YOLO 1.1" exports both produce
``images/`` + ``labels/`` trees, sometimes split into train/valid/test, with
class names in ``data.yaml`` or ``classes.txt``. This script normalises any of
those into ``data/raw/<name>/`` plus a ``source.yaml`` that records the class
mapping, so ``src.prepare_dataset`` can merge it with everything else.

Usage
-----
    python -m src.import_yolo --src path/to/roboflow_export --out khi_team_01 \
        --origin "Roboflow export of our Karachi clips" --license "Own work"

    python -m src.import_yolo --src export/ --out khi_team_01 --dry-run

Anything the alias table cannot map is listed; edit ``source.yaml`` and set
e.g. ``mapping: {"three wheeler": rickshaw}`` then re-run prepare_dataset.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import yaml

from . import classes as cls_mod
from .common import (
    IMAGE_EXTS,
    RAW_DIR,
    ensure_dir,
    load_config,
    setup_logger,
    write_yaml,
)

LOG = setup_logger("import")


def find_export_root(src: Path) -> tuple[Path, Path | None]:
    if (src / "data.yaml").exists():
        return src, src / "data.yaml"
    hits = sorted(src.rglob("data.yaml"))
    if hits:
        return hits[0].parent, hits[0]
    return src, None


def read_names(root: Path, data_yaml: Path | None) -> list[str]:
    if data_yaml and data_yaml.exists():
        data = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
        names = data.get("names")
        if isinstance(names, dict):
            return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
        if isinstance(names, list):
            return [str(n) for n in names]
    for candidate in ["classes.txt", "obj.names", "labels.txt"]:
        for p in root.rglob(candidate):
            lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                return lines
    return []


def find_label(img: Path) -> Path | None:
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] in ("images", "image", "JPEGImages"):
            cand = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
            if cand.exists():
                return cand
    sib = img.with_suffix(".txt")
    return sib if sib.exists() else None


def split_tag(img: Path, root: Path) -> str:
    rel = img.relative_to(root)
    for part in rel.parts[:-1]:
        low = part.lower()
        if low in ("train", "training"):
            return "train"
        if low in ("valid", "val", "validation"):
            return "valid"
        if low in ("test", "testing"):
            return "test"
    return "all"


def run(src: str, out: str, origin: str, license_: str, copy: bool = True,
        dry_run: bool = False, strict: bool = False,
        mapping_json: str | None = None,
        group_regex: str | None = None,
        require_mapped: bool = False,
        max_images: int | None = None) -> Path:
    cfg = load_config()
    root, data_yaml = find_export_root(Path(src))
    if not root.exists():
        raise SystemExit(f"Source not found: {src}")
    names = read_names(root, data_yaml)
    if not names:
        raise SystemExit(
            f"No class names found under {root}. Expected data.yaml, classes.txt or obj.names."
        )
    LOG.info("Export root: %s", root)
    LOG.info("Source classes: %s", names)

    explicit = None
    if mapping_json:
        if Path(mapping_json).exists():
            explicit = json.loads(Path(mapping_json).read_text(encoding="utf-8"))
        else:
            explicit = json.loads(mapping_json)
        LOG.info("Explicit mapping supplied for %d classes", len(explicit))

    mapping = cls_mod.build_mapping(names, explicit=explicit, cfg=cfg, strict=strict)
    unresolved = [k for k, v in mapping.items() if v is None]
    if unresolved:
        LOG.warning("Unmapped classes will be dropped: %s", unresolved)
        LOG.warning("Edit data/raw/%s/source.yaml to map them, then re-run prepare_dataset.", out)

    images = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.is_file())
    pairs = [(p, find_label(p)) for p in images]
    missing = [p for p, l in pairs if l is None]
    if missing:
        LOG.warning("%d images have no label file (they become background images)", len(missing))

    counts = Counter()
    for img, lbl in pairs:
        if lbl is None:
            continue
        for line in lbl.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 5:
                try:
                    counts[names[int(float(parts[0]))]] += 1
                except (ValueError, IndexError):
                    counts["<invalid>"] += 1

    LOG.info("Found %d images, %d boxes", len(pairs), sum(counts.values()))
    for name, n in counts.most_common():
        target = mapping.get(name)
        LOG.info("  %-24s %6d  -> %s", name, n, target or "DROP")

    if dry_run:
        LOG.info("Dry run: nothing written.")
        return Path("(dry run)")

    out_dir = RAW_DIR / out
    img_dir = ensure_dir(out_dir / "images")
    lbl_dir = ensure_dir(out_dir / "labels")
    if out_dir.exists() and any(img_dir.glob("*")):
        raise SystemExit(f"{img_dir} already contains images. Choose another --out or empty it.")

    copied = 0
    skipped_unmapped = 0
    for img, lbl in pairs:
        if max_images and copied >= max_images:
            break
        if require_mapped:
            if lbl is None:
                skipped_unmapped += 1
                continue
            rows = lbl.read_text(encoding="utf-8", errors="ignore").splitlines()
            has_mapped = False
            for line in rows:
                parts = line.split()
                if len(parts) >= 5:
                    try:
                        if mapping.get(names[int(float(parts[0]))]) is not None:
                            has_mapped = True
                            break
                    except (ValueError, IndexError):
                        continue
            if not has_mapped:
                skipped_unmapped += 1
                continue
        tag = split_tag(img, root)
        dst_name = f"{tag}__{img.name}"
        dst_img = img_dir / dst_name
        if copy:
            shutil.copy2(img, dst_img)
        if lbl is not None:
            shutil.copy2(lbl, lbl_dir / Path(dst_name).with_suffix(".txt").name)
        else:
            (lbl_dir / Path(dst_name).with_suffix(".txt").name).write_text("", encoding="utf-8")
        copied += 1

    write_yaml(out_dir / "source.yaml", {
        "name": out,
        "origin": origin,
        "license": license_,
        "url": "",
        "citation": "",
        "classes": names,
        "mapping": mapping,
        "label_space": "source",
        "group_regex": group_regex or r"^(?P<group>[a-z]+__.+?)(\.\d+)?$",
        "notes": "Imported from a YOLO-format export.",
        "imported_from": str(root),
    })
    (out_dir / "import_report.json").write_text(
        json.dumps({"classes": names, "mapping": mapping, "boxes": counts,
                    "images": copied, "skipped_unmapped": skipped_unmapped}, indent=2),
        encoding="utf-8",
    )
    LOG.info("Imported %d images into %s (skipped %d without mapped boxes)",
             copied, out_dir, skipped_unmapped)
    LOG.info("Next: python -m src.prepare_dataset --clean")
    return out_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="unzipped export folder")
    p.add_argument("--out", required=True, help="name under data/raw/")
    p.add_argument("--origin", default="Team annotation export (Roboflow/CVAT)")
    p.add_argument("--license", default="Own work, course use only")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--strict", action="store_true", help="fail on unknown class names instead of dropping")
    p.add_argument("--mapping", dest="mapping_json", default=None,
                   help="JSON file or inline JSON: {source class: target class or null}")
    p.add_argument("--group-regex", default=None,
                   help="named-group regex that defines a clip group (default: per image)")
    p.add_argument("--require-mapped", action="store_true",
                   help="skip images that contain no mapped class (smaller dataset)")
    p.add_argument("--max-images", type=int, default=None)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run(a.src, a.out, a.origin, a.license, dry_run=a.dry_run, strict=a.strict,
        mapping_json=a.mapping_json, group_regex=a.group_regex,
        require_mapped=a.require_mapped, max_images=a.max_images)
