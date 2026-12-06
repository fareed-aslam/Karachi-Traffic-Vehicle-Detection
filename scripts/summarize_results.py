"""Print a clean comparison table from evaluation JSON files.

Usage
-----
    python scripts/summarize_results.py
    python scripts/summarize_results.py --dirs path/to/extra/results results
    python scripts/summarize_results.py --sort map50
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_dir(path: Path, rows: dict) -> None:
    for p in sorted(path.rglob("eval_*.json")):
        if p.name.endswith("_per_image.json"):
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        tag = d.get("tag") or p.stem.replace("eval_", "")
        rows[tag] = d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=["results"])
    ap.add_argument("--sort", default="map50", choices=["map50", "map50_95", "tag"])
    ap.add_argument("--per-class", action="store_true")
    args = ap.parse_args()

    rows: dict[str, dict] = {}
    for d in args.dirs:
        p = Path(d)
        if p.exists():
            load_dir(p, rows)

    if not rows:
        print("No eval_*.json found in:", ", ".join(args.dirs))
        return 1

    items = list(rows.items())
    if args.sort == "tag":
        items.sort(key=lambda kv: kv[0])
    else:
        items.sort(key=lambda kv: kv[1].get(args.sort) or 0, reverse=True)

    print(f"\n{'tag':<26}{'imgs':>6}{'mAP50':>8}{'mAP50-95':>10}{'P':>8}{'R':>8}{'F1':>8}  {'tta':<5}{'CI(mAP50)':<18}data")
    print("-" * 118)
    for tag, d in items:
        ci = d.get("map50_ci95") or {}
        ci_s = f"[{ci['low']:.3f},{ci['high']:.3f}]" if ci else ""
        data = str(d.get("data_yaml", "")).replace("\\", "/").split("/data/processed/")[-1].split("/")[0]
        print(f"{tag:<26}{d.get('n_images', 0):>6}{d.get('map50', 0):>8.3f}{d.get('map50_95', 0):>10.3f}"
              f"{d.get('precision', 0):>8.3f}{d.get('recall', 0):>8.3f}{d.get('f1', 0):>8.3f}  "
              f"{str(d.get('tta', False)):<5}{ci_s:<18}{data}")

    if args.per_class:
        print("\nPer-class AP@0.5")
        classes = []
        for _, d in items:
            for c in d.get("per_class", {}):
                if c not in classes:
                    classes.append(c)
        print(f"{'tag':<26}" + "".join(f"{c[:12]:>14}" for c in classes))
        for tag, d in items:
            print(f"{tag:<26}" + "".join(
                f"{(d.get('per_class', {}).get(c, {}).get('ap50') if d.get('per_class', {}).get(c, {}).get('ap50') is not None else float('nan')):>14.3f}"
                for c in classes
            ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
