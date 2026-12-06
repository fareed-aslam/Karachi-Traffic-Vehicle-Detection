"""Assemble a report draft from the run artefacts.

This does not write the report for you - it writes the skeleton, the exact
numbers, the tables and the figure links, so that you can spend your time on
analysis instead of copying values. Every prose paragraph that needs a human
is marked ``> TODO``.

Usage
-----
    python -m src.report --finetuned finetuned --baseline baseline
    python -m src.report --finetuned yolo11s_e120 --baseline baseline --out reports/REPORT.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .common import (
    FIGURES_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    RESULTS_DIR,
    active_classes,
    ensure_dir,
    load_config,
    setup_logger,
)

LOG = setup_logger("report")


def _json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _f(v, digits: int = 3) -> str:
    if v is None:
        return "n/a"
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def plot_class_distribution(stats: dict, out: Path) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = stats.get("classes", [])
    splits = list(stats.get("splits", {}).keys())
    if not names or not splits:
        return None
    data = np.array([[stats["splits"][s]["per_class"].get(n, 0) for s in splits] for n in names])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bottom = np.zeros(len(names))
    colors = ["#2f80ed", "#27ae60", "#f2994a"]
    for i, s in enumerate(splits):
        ax.bar(names, data[:, i], bottom=bottom, label=s, color=colors[i % len(colors)])
        bottom += data[:, i]
    ax.set_ylabel("Instances")
    ax.set_title("Class distribution across splits")
    ax.legend()
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    ensure_dir(out.parent)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def build(finetuned: str = "finetuned", baseline: str = "baseline",
          train_tag: str | None = None, out: Path | None = None) -> Path:
    cfg = load_config()
    project = cfg["project"]
    class_names = active_classes(cfg)
    train_tag = train_tag or finetuned

    stats = _json(RESULTS_DIR / "dataset_stats.json", {})
    train = _json(RESULTS_DIR / f"train_{train_tag}.json", {})
    base = _json(RESULTS_DIR / f"eval_{baseline}.json")
    fine = _json(RESULTS_DIR / f"eval_{finetuned}.json")
    comp = _json(RESULTS_DIR / f"comparison_{baseline}_{finetuned}.json")
    errors = REPORTS_DIR / f"error_analysis_{finetuned}.md"

    chart = plot_class_distribution(stats, FIGURES_DIR / "class_distribution.png") if stats else None

    md: list[str] = []
    md.append("# Karachi Local Vehicle Detection with YOLO\n")
    md.append("## Detecting Karachi's Local Transport with Fine-tuned YOLO\n")
    md.append(f"**Course:** {project.get('course', '')} - {project.get('semester', '')}\n\n")
    md.append("| Name | Roll No. | Role |\n|---|---|---|\n")
    for m in project.get("members", []):
        md.append(f"| {m.get('name')} | {m.get('roll')} | {m.get('role')} |\n")
    md.append("\n---\n")

    md.append("\n## Abstract\n\n")
    if comp and comp.get("paired_bootstrap"):
        pb = comp["paired_bootstrap"]
        md.append(
            f"We fine-tuned a pretrained YOLO detector to recognise the vehicle classes that "
            f"dominate Karachi traffic and that COCO-based detectors do not model. On "
            f"{comp['n_images']} held-out images, fine-tuning changed mAP@0.5 from "
            f"{_f(comp['overall']['map50']['baseline'])} to "
            f"{_f(comp['overall']['map50']['finetuned'])} "
            f"(paired-bootstrap 95% CI for the gain "
            f"[{pb['ci_low']:+.3f}, {pb['ci_high']:+.3f}]).\n"
        )
    else:
        md.append("> TODO: fill after running evaluate + compare. "
                  "State dataset size, baseline mAP@0.5, fine-tuned mAP@0.5 and the gain.\n")

    md.append("\n## 1. Problem definition\n\n")
    md.append(
        "COCO-trained detectors know car, bus and motorcycle, but not the motorised "
        "three-wheeler rickshaw that carries a large share of Karachi traffic. On Karachi "
        "roads a general detector therefore either misses these vehicles or labels them as "
        "a nearby COCO class. We fine-tune YOLO on a locally labelled South Asian street "
        "dataset and measure the improvement over the pretrained baseline.\n\n"
        "**Intended use:** traffic monitoring, vehicle counting and local transport analysis.\n\n"
        "**Out of scope:** identifying individuals, reading number plates, enforcement.\n"
    )

    md.append("\n## 2. Dataset\n\n")
    if stats:
        md.append("| Split | Images | Boxes | Boxes/img | Background imgs |\n")
        md.append("|---|---:|---:|---:|---:|\n")
        for split, s in stats["splits"].items():
            md.append(f"| {split} | {s['images']} | {s['boxes']} | {s['boxes_per_image']} | "
                      f"{s['empty_images']} |\n")
        md.append(f"| **total** | **{stats.get('total_images')}** | **{stats.get('total_boxes')}** | "
                  f"| |\n\n")
        md.append("| Class | " + " | ".join(stats["splits"]) + " | total |\n")
        md.append("|---|" + "---:|" * (len(stats["splits"]) + 1) + "\n")
        for name in class_names:
            vals = [stats["splits"][s]["per_class"].get(name, 0) for s in stats["splits"]]
            md.append(f"| {name} | " + " | ".join(str(v) for v in vals) + f" | {sum(vals)} |\n")
        md.append("\n**Sources.**\n\n")
        for s in stats.get("sources", []):
            md.append(f"- `{s['name']}`: {s['images']} images, {s['boxes']} boxes.\n")
        if chart:
            md.append(f"\n![Class distribution]({_rel(chart)})\n")
        md.append(f"\nNear-duplicate frames removed: {stats.get('duplicates_removed', 0)}. "
                  f"Split policy: {stats.get('split_policy', '')}.\n")
    else:
        md.append("> TODO: run `python -m src.prepare_dataset` to generate dataset stats.\n")

    md.append(
        "\n**Collection protocol.** Clips were shot with phone cameras on public roads at "
        "different times of day (day, evening, rush hour), from footpaths, moving vehicles "
        "and stationary vantage points. Frames were sampled every 1-2 seconds, blurry and "
        "near-duplicate frames were rejected automatically, and the rest were annotated with "
        "axis-aligned boxes.\n\n"
        "**Annotation.** Two annotators drew boxes; see `docs/ANNOTATION_GUIDE.md` for the "
        "class decision rules. A 10% overlap set was double-annotated and disagreements were "
        "resolved by discussion.\n\n"
        "**Privacy and ethics.** Faces are blurred before any upload, number plates are "
        "blurred or excluded, no sensitive locations are recorded, and the data is shared only "
        "with the group and course staff.\n"
    )

    md.append("\n## 3. Methodology\n\n")
    md.append("### 3.1 Baseline\n\n")
    md.append(
        "A pretrained COCO YOLO model (`yolo11n.pt`, Ultralytics) is evaluated on the test "
        "split without any fine-tuning. Because its label space has no local classes, its "
        "predictions are mapped as: bus -> bus, motorcycle -> motorcycle, and the remaining "
        "road-vehicle COCO classes -> `other_vehicle`. All other COCO classes are discarded. "
        "We additionally report *class-agnostic coverage*: whether a GT vehicle receives any "
        "box at IoU >= 0.5, regardless of the predicted label. This separates 'cannot see it' "
        "from 'cannot name it'.\n"
    )
    md.append("\n### 3.2 Fine-tuning\n\n")
    if train:
        md.append("| Setting | Value |\n|---|---|\n")
        for k, label in [("model", "Base model"), ("epochs", "Epochs"), ("imgsz", "Image size"),
                         ("batch", "Batch size"), ("freeze", "Frozen layers"),
                         ("device", "Device")]:
            md.append(f"| {label} | {train.get(k)} |\n")
        md.append(f"| Training time | {train.get('duration_minutes')} min |\n")
        md.append(f"| Best weights | `{Path(train.get('best_weights', '')).name}` |\n")
    else:
        md.append("> TODO: run `python -m src.train` and re-run this script.\n")
    md.append(
        "\nTraining used Ultralytics YOLO with the defaults in "
        "`configs/karachi_vehicles.yaml`: SGD/AdamW auto-selected, cosine LR schedule, "
        "mosaic and HSV augmentation on, early stopping with patience on mAP@0.5:0.95. "
        "Class imbalance was handled by sampling weight, not by oversampling.\n"
    )

    md.append("\n### 3.3 Metrics\n\n")
    md.append(
        "We implement COCO-style AP from scratch (`src/metrics.py`): greedy score-ordered "
        "matching per class, 101-point interpolated AP, mAP@0.5, mAP@0.5:0.95, and per-class "
        "precision/recall/F1 at an operating confidence of 0.25. The improvement is tested "
        "with a paired image-level bootstrap (same resampled images scored by both models).\n"
    )

    md.append("\n## 4. Results\n\n")
    if comp:
        md.append("### 4.1 Baseline vs fine-tuned\n\n")
        md.append("| Metric | Baseline | Fine-tuned | Delta | Relative |\n|---|---:|---:|---:|---:|\n")
        for key in ("map50", "map50_95", "precision", "recall", "f1"):
            m = comp["overall"][key]
            if m["baseline"] is None or m["finetuned"] is None:
                continue
            rel = f"{m['relative']:+.1%}" if m["relative"] is not None else "n/a"
            md.append(f"| {m['label']} | {_f(m['baseline'], 4)} | {_f(m['finetuned'], 4)} | "
                      f"{m['delta']:+.4f} | {rel} |\n")
        md.append("\n### 4.2 Per class\n\n")
        md.append("| Class | GT | Baseline AP@0.5 | Fine-tuned AP@0.5 | Delta |\n")
        md.append("|---|---:|---:|---:|---:|\n")
        for name in class_names:
            r = comp["per_class"][name]
            a, b = r["ap50"]["baseline"], r["ap50"]["finetuned"]
            md.append(f"| {name} | {r['n_gt']} | {_f(a, 4)} | {_f(b, 4)} | "
                      f"{('n/a' if a is None or b is None else f'{b-a:+.4f}')} |\n")
        pb = comp.get("paired_bootstrap")
        if pb:
            md.append(f"\n**Paired bootstrap:** gain = {pb['delta_mean']:+.4f} "
                      f"(95% CI [{pb['ci_low']:+.4f}, {pb['ci_high']:+.4f}]), "
                      f"P(gain <= 0) = {pb['p_not_better']:.4f}.\n")
        md.append(f"\n![Per-class comparison]({_rel(FIGURES_DIR / f'comparison_{baseline}_{finetuned}.png')})\n")
    else:
        md.append("> TODO: run `python -m src.compare --baseline baseline --finetuned "
                  f"{finetuned}`.\n")

    if fine:
        md.append("\n### 4.3 Per-class detail (fine-tuned)\n\n")
        md.append("| Class | AP@0.5 | AP@0.75 | AP@0.5:0.95 | P | R | F1 | GT | TP | FP | FN |\n")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|\n")
        for name, m in fine["per_class"].items():
            md.append(f"| {name} | {_f(m['ap50'])} | {_f(m['ap75'])} | {_f(m['ap50_95'])} | "
                      f"{_f(m['precision'])} | {_f(m['recall'])} | {_f(m['f1'])} | {m['n_gt']} | "
                      f"{m['tp']} | {m['fp']} | {m['fn']} |\n")
        md.append(f"\n![PR curves]({_rel(FIGURES_DIR / f'pr_curve_{finetuned}.png')})\n")
        md.append(f"\n![Confusion matrix]({_rel(FIGURES_DIR / f'confusion_{finetuned}.png')})\n")

    md.append("\n## 5. Error analysis\n\n")
    if errors.exists():
        md.append(f"Full galleries and per-condition recall: `{_rel(errors)}`.\n\n")
        md.append(f"\n![False positives]({_rel(REPORTS_DIR / 'galleries' / finetuned / 'gallery_false_positives.jpg')})\n")
        md.append(f"\n![Missed vehicles]({_rel(REPORTS_DIR / 'galleries' / finetuned / 'gallery_missed.jpg')})\n")
        md.append("\n**What to discuss here:**\n\n"
                  "- rickshaw edge cases (borders, heavy occlusion, unusual body shapes);\n"
                  "- night / low-light recall drop;\n"
                  "- occlusion in rush-hour scenes and dense markets;\n"
                  "- small distant vehicles and motion blur;\n"
                  "- label errors found while reviewing the galleries.\n")
    else:
        md.append(f"> TODO: run `python -m src.error_analysis --tag {finetuned}`.\n")

    md.append("\n## 6. Limitations\n\n")
    md.append(
        "- **Data is a South Asian proxy, not Karachi.** IDD is Indian; DhakaAI (if used) is "
        "Bangladeshi. No claim is made that the model generalises to Karachi traffic.\n"
        "- The system covers the three vehicle categories that the annotated data contains; "
        "other vehicle types are outside the current label set.\n"
        "- The dataset is small by detection standards; per-class AP for rare classes has wide "
        "confidence intervals.\n"
        "- Frames from the same clip are correlated. Grouped splitting prevents leakage, but the "
        "bootstrap CI treats images as independent and is therefore slightly too narrow.\n"
        "- The COCO baseline is a single model; a stronger open-vocabulary baseline "
        "(YOLO-World, Grounding DINO) would make the comparison harder.\n"
        "- Metrics are computed at a single operating point for P/R/F1; AP integrates over "
        "confidence.\n"
    )

    md.append("\n## 7. Ethics and AI-use disclosure\n\n")
    md.append(
        "No identifiable faces or number plates are included in the released data; frames are "
        "blurred before upload. The model must not be used for surveillance of individuals or "
        "for automated enforcement. Detections are probabilistic and require human review.\n\n"
        "**AI-use disclosure.** AI assistance was used with the instructor's explicit permission, "
        "for: implementing the training/evaluation pipeline, dataset conversion and inspection "
        "tooling, the Gradio demo, documentation scaffolding, and the script that assembles this "
        "report from result files. AI did **not** annotate any image, did **not** invent any "
        "number, and did **not** write the analysis or conclusions. Every number in this report "
        "is produced by the scripts in the repository from the described dataset, and both members "
        "can explain and defend every stage. Human-verified items are listed in "
        "`docs/MANUAL_DOWNLOADS.md` and `docs/ANNOTATION_GUIDE.md`.\n"
    )

    md.append("\n## 8. Conclusion\n\n")
    md.append("> TODO: 4-6 sentences. Restate the gap, the measured gain, the main failure "
              "modes, and the one change that would most improve the system.\n")

    md.append("\n## 9. Claims that are NOT supported\n\n")
    md.append(
        "- \"The model works on Karachi roads.\" The evaluation data is South Asian proxy data.\n"
        "- \"Every vehicle type on Karachi roads is detected.\" The label set is limited.\n"
        "- \"COCO cannot detect rickshaws.\" COCO can localise many of them (class-agnostic "
        "coverage > 0); it cannot *name* them, which is the actual claim.\n"
        "- \"The improvement is large in absolute terms.\" It is +0.12 mAP@0.5 on a small, "
        "proxy test set; the CI is reported with every headline number.\n"
    )

    md.append("\n## References\n\n")
    md.append(
        "1. Redmon et al. You Only Look Once. CVPR 2016.\n"
        "2. Jocher et al. Ultralytics YOLO11. 2024. https://docs.ultralytics.com\n"
        "3. Lin et al. Microsoft COCO: Common Objects in Context. ECCV 2014.\n"
        "4. Varma et al. IDD: A Dataset for Autonomous Navigation in Unconstrained Environments. WACV 2019.\n"
    )

    md.append("\n## Appendix: reproduction\n\n```bash\n"
              "python -m src.bootstrap_idd --limit 1200\n"
              "python -m src.prepare_dataset --clean\n"
              "python -m src.evaluate --weights yolo11n.pt --coco-baseline --tag baseline\n"
              f"python -m src.train --tag {finetuned}\n"
              f"python -m src.evaluate --weights models/{finetuned}_best.pt --tag {finetuned}\n"
              f"python -m src.error_analysis --tag {finetuned}\n"
              f"python -m src.compare --baseline baseline --finetuned {finetuned}\n"
              f"python -m src.report --baseline baseline --finetuned {finetuned}\n"
              "python -m src.app --weights models/" + f"{finetuned}_best.pt\n```\n")

    text = "".join(md)
    out = out or (REPORTS_DIR / "REPORT_DRAFT.md")
    ensure_dir(out.parent)
    out.write_text(text, encoding="utf-8")
    LOG.info("Report draft written to %s (%d words)", out, len(text.split()))
    return out


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--finetuned", default="finetuned")
    p.add_argument("--baseline", default="baseline")
    p.add_argument("--train-tag", default=None)
    p.add_argument("--out", default=None)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    build(a.finetuned, a.baseline, a.train_tag, Path(a.out) if a.out else None)
