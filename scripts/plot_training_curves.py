"""Plot per-epoch training curves from Ultralytics `results.csv` files.

Kaggle kernels keep `runs/finetune/<tag>/results.csv` in their output, but the
artifact zip only carries results/reports/models. This script turns those CSVs
into report-ready figures, and can compare several runs on one axis.

Usage
-----
    python scripts/plot_training_curves.py --csv "path/to/csv_*/**/results.csv"
    python scripts/plot_training_curves.py --csv runs/finetune/*/results.csv --out reports/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load(path: Path) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        print(f"skip {path}: {exc}")
        return None
    df.columns = [c.strip() for c in df.columns]
    if "epoch" not in df.columns:
        return None
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--out", default="reports/figures")
    ap.add_argument("--label", default=None, help="label for a single run")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    for pattern in args.csv:
        for p in sorted(Path().glob(pattern)) if any(ch in pattern for ch in "*?[") else [Path(pattern)]:
            if not p.exists() or p.suffix.lower() != ".csv":
                continue
            df = load(p)
            if df is None or df.empty:
                continue
            tag = p.parent.name if p.stem.lower() == "results" else p.stem
            tag = tag.removeprefix("train_").removesuffix("_epochs")
            runs.append((tag, p, df))

    if not runs:
        print("No results.csv files found.")
        return 1

    # per-run curves
    for tag, path, df in runs:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
        x = df["epoch"]
        if "metrics/mAP50(B)" in df:
            axes[0].plot(x, df["metrics/mAP50(B)"], label="mAP@0.5", color="#2f80ed")
            axes[0].plot(x, df["metrics/mAP50-95(B)"], label="mAP@0.5:0.95", color="#27ae60")
            axes[0].set_ylabel("mAP")
            axes[0].legend(fontsize=8)
        if "metrics/precision(B)" in df:
            axes[1].plot(x, df["metrics/precision(B)"], label="precision", color="#9b51e0")
            axes[1].plot(x, df["metrics/recall(B)"], label="recall", color="#f2994a")
            axes[1].set_ylabel("score")
            axes[1].legend(fontsize=8)
        loss_cols = [c for c in ("train/box_loss", "train/cls_loss", "train/dfl_loss") if c in df]
        for c in loss_cols:
            axes[2].plot(x, df[c], label=c.split("/")[-1])
        if loss_cols:
            axes[2].set_ylabel("train loss")
            axes[2].legend(fontsize=8)
        for ax in axes:
            ax.set_xlabel("epoch")
            ax.grid(alpha=0.3)
        fig.suptitle(f"Training curve - {tag}", fontsize=11)
        fig.tight_layout()
        dst = out_dir / f"training_curve_{tag}.png"
        fig.savefig(dst, dpi=160)
        plt.close(fig)
        print("wrote", dst)

    # combined mAP@0.5 comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for tag, path, df in runs:
        if "metrics/mAP50(B)" in df:
            ax.plot(df["epoch"], df["metrics/mAP50(B)"], label=tag, linewidth=1.8)
    ax.set_xlabel("epoch")
    ax.set_ylabel("mAP@0.5")
    ax.set_title("Validation mAP@0.5 by epoch")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    dst = out_dir / "training_curves_compare.png"
    fig.savefig(dst, dpi=160)
    plt.close(fig)
    print("wrote", dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
