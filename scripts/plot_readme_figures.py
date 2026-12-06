"""Render README benchmark and training figures from the published aggregates."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator, PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MEDIA = ROOT / "docs" / "media"
BACKGROUND = "#F7FAFC"
INK = "#122E42"
MUTED = "#486172"
TEAL = "#006E67"
BLUE = "#38558B"


def create_chart(title: str, subtitle: str):
    figure, axis = plt.subplots(figsize=(10, 4.8), dpi=160)
    figure.patch.set_facecolor(BACKGROUND)
    axis.set_facecolor(BACKGROUND)
    figure.text(0.085, 0.91, title, fontsize=24, weight="bold", color=INK)
    figure.text(0.085, 0.84, subtitle, fontsize=11, color=MUTED)
    figure.subplots_adjust(left=0.085, right=0.95, top=0.70, bottom=0.19)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#C8D8E0")
    axis.tick_params(colors=MUTED, length=0, pad=9)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#DCE6EB", linewidth=0.85)
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    return figure, axis


def benchmark_chart() -> None:
    figure, axis = create_chart("Average precision by vehicle class", "Held-out proxy split · 139 images · IoU 0.50")
    names = ("rickshaw", "bus", "motorcycle")
    x = np.arange(len(names))
    series = (
        ("baseline_xl", "COCO baseline", BLUE, -0.17),
        ("xl_yolo11l_768", "Fine-tuned YOLO11l", TEAL, 0.17),
    )
    for filename, legend, color, offset in series:
        evaluation = json.loads((RESULTS / f"eval_{filename}.json").read_text(encoding="utf-8"))
        values = [evaluation["per_class"][name]["ap50"] for name in names]
        bars = axis.bar(x + offset, values, 0.28, color=color, label=legend)
        axis.bar_label(bars, labels=[f"{value:.1%}" for value in values], padding=5, color=INK, fontsize=10)
    axis.set_xticks(x, ["Auto-rickshaw", "Bus / coach", "Motorcycle"], color=INK, fontsize=12)
    axis.set_ylim(0, 1)
    axis.yaxis.set_major_locator(MultipleLocator(0.25))
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1.05), ncols=2, frameon=False, labelcolor=INK)
    figure.savefig(MEDIA / "benchmark-ap50.png")
    plt.close(figure)


def validation_chart() -> None:
    figure, axis = create_chart("Validation AP during fine-tuning", "YOLO11l · 768 px input · 70 training epochs")
    with (RESULTS / "train_xl_yolo11l_768_epochs.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    epochs = [int(row["epoch"]) for row in rows]
    for key, label, color in (
        ("metrics/mAP50(B)", "mAP@0.5", TEAL),
        ("metrics/mAP50-95(B)", "mAP@0.5:0.95", BLUE),
    ):
        axis.plot(epochs, [float(row[key]) for row in rows], label=label, color=color, lw=2)
    axis.set_xlabel("Epoch", color=MUTED, labelpad=9)
    axis.set_xlim(1, max(epochs))
    axis.set_ylim(0, 0.8)
    axis.yaxis.set_major_locator(MultipleLocator(0.2))
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1.05), ncols=2, frameon=False, labelcolor=INK)
    figure.savefig(MEDIA / "validation-curves.png")
    plt.close(figure)


if __name__ == "__main__":
    MEDIA.mkdir(parents=True, exist_ok=True)
    benchmark_chart()
    validation_chart()
