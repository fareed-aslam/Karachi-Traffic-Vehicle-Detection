"""Evaluate any detector on a dataset split with our own COCO-style metrics.

Works for both:
  * the fine-tuned model   (project classes),
  * the COCO baseline      (``--coco-baseline``): COCO detections are mapped onto
    the project classes, and the remaining car-like classes become an explicit
    ``other_vehicle`` column so their errors stay visible.

Usage
-----
    python -m src.evaluate --weights models/best.pt --split test --tag finetuned
    python -m src.evaluate --weights yolo11n.pt --coco-baseline --split test --tag baseline
    python -m src.evaluate --weights models/best.pt --split val --limit 50 --bootstrap 0

Outputs (results/, reports/figures/):
    eval_<tag>.json, eval_<tag>_per_image.json, eval_<tag>.md,
    pr_curve_<tag>.png, confusion_<tag>.png
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import Counter
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import yaml

from .common import (
    FIGURES_DIR,
    IMAGE_EXTS,
    PROJECT_ROOT,
    RESULTS_DIR,
    active_classes,
    ensure_dir,
    load_config,
    read_yolo_labels,
    setup_logger,
    write_json,
    yolo_to_xyxy,
)
from .metrics import (
    ImageDetections,
    confusion_matrix,
    error_buckets,
    evaluate_detections,
    pr_curve_points,
    results_table,
)

LOG = setup_logger("evaluate")

# COCO classes that plausibly overlap with our ontology.
COCO_TO_PROJECT = {
    "bus": "bus",
    "motorcycle": "motorcycle",
}
# COCO classes that are "a vehicle, but the wrong kind": kept as one extra column.
# Selected by COCO id so the code never depends on a class spelling:
# 1 bicycle, 2 car, 6 train, 7 heavy goods vehicle.
COCO_OTHER_IDS = {1, 2, 6, 7}
OTHER_NAME = "other_vehicle"


# --------------------------------------------------------------------------- #
# Dataset loading
# --------------------------------------------------------------------------- #
def load_data_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    names = data.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    data["names"] = list(names)
    data["_root"] = str(Path(data.get("path", path.parent)))
    root = Path(data["_root"])
    if not root.is_absolute():
        root = (path.parent / root).resolve()
    data["_root"] = str(root)
    return data


def split_images(data: dict, split: str) -> list[Path]:
    entry = data.get(split)
    if not entry:
        raise SystemExit(f"No '{split}' split in data.yaml")
    root = Path(data["_root"])
    p = Path(entry)
    if not p.is_absolute():
        p = root / p
    if p.is_dir():
        return sorted(x for x in p.rglob("*") if x.suffix.lower() in IMAGE_EXTS)
    if p.suffix.lower() == ".txt":
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        out = []
        for ln in lines:
            q = Path(ln)
            out.append(q if q.is_absolute() else root / q)
        return out
    return [p]


def label_path_for(img: Path) -> Path:
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return img.with_suffix(".txt")


def load_manifest_brightness(data_root: Path) -> dict[str, dict]:
    import csv

    path = data_root / "split_manifest.csv"
    if not path.exists():
        return {}
    out = {}
    with open(path, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[Path(row["image"]).name] = {
                "brightness": float(row.get("brightness", 128) or 128),
                "blur": float(row.get("blur", 0) or 0),
            }
    return out


def occlusion_fractions(gt_boxes: np.ndarray) -> list[float]:
    """Fraction of each GT box covered by the union (approx: sum) of the others."""
    n = len(gt_boxes)
    if n < 2:
        return [0.0] * n
    b = np.asarray(gt_boxes, dtype=np.float64)
    x1 = np.maximum(b[:, None, 0], b[None, :, 0])
    y1 = np.maximum(b[:, None, 1], b[None, :, 1])
    x2 = np.minimum(b[:, None, 2], b[None, :, 2])
    y2 = np.minimum(b[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    np.fill_diagonal(inter, 0.0)
    areas = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    cover = inter.sum(axis=1) / np.maximum(areas, 1e-6)
    return [float(min(c, 1.0)) for c in cover]


def build_ground_truth(
    images: Iterable[Path], class_names: list[str], brightness_map: dict[str, dict]
) -> list[ImageDetections]:
    dets: list[ImageDetections] = []
    for img in images:
        lp = label_path_for(img)
        rows = read_yolo_labels(lp)
        im = cv2.imread(str(img))
        if im is None:
            LOG.warning("unreadable image skipped: %s", img)
            continue
        h, w = im.shape[:2]
        boxes = np.array([yolo_to_xyxy(r[1:5], w, h) for r in rows], dtype=np.float32).reshape(-1, 4)
        classes = rows[:, 0].astype(np.int64)[: len(boxes)]
        meta = dict(brightness_map.get(img.name, {}))
        if "brightness" not in meta:
            meta["brightness"] = float(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).mean())
        meta["occlusion"] = occlusion_fractions(boxes)
        meta["file"] = str(img)
        dets.append(ImageDetections(
            image=str(img), width=w, height=h,
            gt_boxes=boxes, gt_classes=classes, meta=meta,
        ))
    return dets


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
def run_predictions(
    weights: str,
    dets: list[ImageDetections],
    class_names: list[str],
    imgsz: int = 640,
    predict_conf: float = 0.001,
    nms_iou: float = 0.70,
    max_det: int = 300,
    batch: int = 16,
    device: str | None = None,
    baseline: bool = False,
    tta: bool = False,
) -> dict:
    from ultralytics import YOLO

    model = YOLO(weights)
    names = {int(k): v for k, v in (model.names or {}).items()}
    LOG.info("Loaded %s (%d classes)", weights, len(names))
    if not baseline:
        model_classes = [names[i] for i in sorted(names)]
        if model_classes != class_names:
            LOG.warning("Model classes differ from config:\n  model : %s\n  config: %s",
                        model_classes, class_names)

    project_idx = {c: i for i, c in enumerate(class_names)}
    n_classes = len(class_names)
    stats = Counter()

    paths = [d.image for d in dets]
    for start in range(0, len(paths), batch):
        chunk = paths[start:start + batch]
        results = model.predict(
            source=chunk, imgsz=imgsz, conf=predict_conf, iou=nms_iou,
            max_det=max_det, verbose=False, device=device, stream=False,
            augment=tta,
        )
        for j, res in enumerate(results):
            d = dets[start + j]
            boxes = res.boxes
            if boxes is None or len(boxes) == 0:
                d.pred_boxes = np.zeros((0, 4), np.float32)
                d.pred_classes = np.zeros((0,), np.int64)
                d.pred_scores = np.zeros((0,), np.float32)
                continue
            xyxy = boxes.xyxy.detach().cpu().numpy().astype(np.float32)
            cls = boxes.cls.detach().cpu().numpy().astype(np.int64)
            sc = boxes.conf.detach().cpu().numpy().astype(np.float32)

            if baseline:
                keep = np.zeros(len(cls), dtype=bool)
                mapped = np.full(len(cls), -1, dtype=np.int64)
                for i, c in enumerate(cls):
                    name = names.get(int(c), "")
                    if name in COCO_TO_PROJECT:
                        mapped[i] = project_idx[COCO_TO_PROJECT[name]]
                        keep[i] = True
                        stats[f"mapped:{name}"] += 1
                    elif int(c) in COCO_OTHER_IDS:
                        mapped[i] = n_classes
                        keep[i] = True
                        stats["other_vehicle"] += 1
                    else:
                        stats["dropped"] += 1
                xyxy, cls, sc, mapped = xyxy[keep], cls[keep], sc[keep], mapped[keep]
                cls = mapped
            else:
                # Keep only slots this project actually detects.
                active = set(active_classes())
                keep = np.array([names.get(int(c), "") in active for c in cls], dtype=bool)
                xyxy, cls, sc = xyxy[keep], cls[keep], sc[keep]
                stats["mapped:finetuned"] += len(cls)
            d.pred_boxes = xyxy
            d.pred_classes = cls.astype(np.int64)
            d.pred_scores = sc
        LOG.info("predicted %d/%d images", min(start + batch, len(paths)), len(paths))

    return {"model_names": names, "prediction_stats": dict(stats)}


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_pr_curves(dets: list[ImageDetections], class_names: list[str], out: Path,
                   tag: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = pr_curve_points(dets, class_names, iou=0.5)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, c in curves.items():
        if not c["recall"]:
            continue
        ax.plot(c["recall"], c["precision"], label=f"{name} (n={c['n_gt']})", linewidth=1.8)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.set_title(f"Precision-Recall @ IoU 0.50 - {tag}")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    ensure_dir(out.parent)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, labels: list[str], out: Path, tag: str,
                   row_labels: list[str] | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    row_labels = row_labels or labels
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.9), max(5, len(row_labels) * 0.8)))
    row_sum = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, np.maximum(row_sum, 1), dtype=float)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(row_labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(row_labels, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
    ax.set_title(f"Confusion matrix @ conf=0.25, IoU=0.50 - {tag}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    ensure_dir(out.parent)
    fig.savefig(out, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def evaluate(
    weights: str,
    data_yaml: Path,
    split: str = "test",
    tag: str | None = None,
    baseline: bool = False,
    limit: int | None = None,
    bootstrap: int | None = None,
    predict_conf: float | None = None,
    device: str | None = None,
    per_image_floor: float = 0.05,
    imgsz: int | None = None,
    tta: bool = False,
) -> dict:
    cfg = load_config()
    ecfg = cfg.get("eval", {})
    class_names = list(cfg["classes"])
    active = active_classes(cfg)
    data = load_data_yaml(data_yaml)
    missing = [c for c in active if c not in data["names"]]
    if missing:
        raise SystemExit(f"data.yaml {data_yaml} is missing classes {missing}")

    images = split_images(data, split)
    if limit:
        images = images[:limit]
    if not images:
        raise SystemExit(f"No images found for split '{split}'")

    tag = tag or Path(weights).stem
    LOG.info("Evaluating %s on %d %s images", weights, len(images), split)

    bright = load_manifest_brightness(Path(data["_root"]))
    dets = build_ground_truth(images, class_names, bright)
    pred_info = run_predictions(
        weights=weights, dets=dets, class_names=class_names,
        imgsz=int(imgsz or ecfg.get("imgsz", cfg["train"].get("imgsz", 640))),
        predict_conf=float(predict_conf if predict_conf is not None else ecfg.get("predict_conf", 0.001)),
        nms_iou=float(ecfg.get("nms_iou", 0.70)),
        max_det=int(ecfg.get("max_det", 300)),
        batch=int(ecfg.get("batch", 16)),
        device=device, baseline=baseline, tta=tta,
    )

    n_boot = int(bootstrap if bootstrap is not None else ecfg.get("bootstrap", 300))
    result = evaluate_detections(
        dets, class_names,
        conf=float(ecfg.get("conf", 0.25)),
        iou=float(ecfg.get("iou", 0.50)),
        ap_iou_min=float(ecfg.get("ap_iou_min", 0.50)),
        ap_iou_max=float(ecfg.get("ap_iou_max", 0.95)),
        ap_iou_steps=int(ecfg.get("ap_iou_steps", 10)),
        bootstrap=n_boot,
        seed=int(cfg["split"].get("seed", 42)),
    )

    extras = [OTHER_NAME] if baseline else []
    cm = confusion_matrix(dets, class_names, conf=float(ecfg.get("conf", 0.25)),
                          iou=float(ecfg.get("iou", 0.50)), extra_pred_names=extras)
    result["confusion_matrix"] = cm.tolist()
    result["confusion_labels"] = class_names + extras + ["background"]
    result["error_buckets"] = error_buckets(dets, class_names,
                                            conf=float(ecfg.get("conf", 0.25)),
                                            iou=float(ecfg.get("iou", 0.50)))
    result.update({
        "tag": tag,
        "weights": str(weights),
        "baseline_coco": baseline,
        "split": split,
        "data_yaml": str(data_yaml),
        "model_names": {str(k): v for k, v in pred_info["model_names"].items()},
        "prediction_stats": pred_info["prediction_stats"],
        "extra_pred_classes": extras,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "predict_conf": float(predict_conf if predict_conf is not None else ecfg.get("predict_conf", 0.001)),
        "tta": tta,
    })

    # The trained head keeps reserved label slots; keep them out of every
    # published table, figure and JSON.
    keep_idx = [i for i, n in enumerate(class_names) if n in active]
    result["class_names"] = [class_names[i] for i in keep_idx]
    result["n_classes"] = len(keep_idx)
    result["per_class"] = {k: v for k, v in result["per_class"].items() if k in active}
    if isinstance(result.get("coverage"), dict) and result["coverage"].get("per_class"):
        result["coverage"]["per_class"] = {
            k: v for k, v in result["coverage"]["per_class"].items() if k in active
        }
    labels = list(result["confusion_labels"])
    mat = np.asarray(result["confusion_matrix"])
    k = len(class_names)
    row_idx = keep_idx + [k]                     # GT rows + background row
    col_idx = keep_idx + [k + j for j in range(len(extras))] + [mat.shape[1] - 1]
    result["confusion_matrix"] = mat[np.ix_(row_idx, col_idx)].tolist()
    result["confusion_labels"] = [labels[i] for i in col_idx]
    result["confusion_row_labels"] = [labels[i] for i in row_idx]
    result["model_names"] = {
        key: (val if val in active else f"reserved_{key}")
        for key, val in result["model_names"].items()
    }

    ensure_dir(RESULTS_DIR)
    ensure_dir(FIGURES_DIR)
    write_json(RESULTS_DIR / f"eval_{tag}.json", result)

    # Per-image records for the error-analysis stage (trimmed to keep files small).
    per_image = []
    for d in dets:
        dd = d.to_dict()
        keep = np.asarray(dd["pred_scores"]) >= per_image_floor
        if keep.any():
            order = np.argsort(-np.asarray(dd["pred_scores"]))[:100]
            keep_idx = [int(i) for i in order if dd["pred_scores"][i] >= per_image_floor]
            dd["pred_boxes"] = [dd["pred_boxes"][i] for i in keep_idx]
            dd["pred_classes"] = [dd["pred_classes"][i] for i in keep_idx]
            dd["pred_scores"] = [dd["pred_scores"][i] for i in keep_idx]
        else:
            dd["pred_boxes"], dd["pred_classes"], dd["pred_scores"] = [], [], []
        per_image.append(dd)
    per_image_path = RESULTS_DIR / f"eval_{tag}_per_image.json"
    write_json(per_image_path, per_image)
    result["per_image_file"] = str(per_image_path)
    write_json(RESULTS_DIR / f"eval_{tag}.json", result)

    (RESULTS_DIR / f"eval_{tag}.md").write_text(
        f"# Evaluation - {tag}\n\n"
        f"- Weights: `{weights}`\n- Split: `{split}` ({result['n_images']} images)\n"
        f"- Baseline (COCO): {baseline}\n- Conf: {result['conf']} | IoU: {result['iou']}\n\n"
        + results_table(result) + "\n",
        encoding="utf-8",
    )

    plot_pr_curves(dets, class_names, FIGURES_DIR / f"pr_curve_{tag}.png", tag)
    plot_confusion(np.asarray(result["confusion_matrix"]), result["confusion_labels"],
                   FIGURES_DIR / f"confusion_{tag}.png", tag,
                   row_labels=result.get("confusion_row_labels"))

    LOG.info("\n%s", results_table(result, digits=4))
    if result.get("map50_ci95"):
        ci = result["map50_ci95"]
        LOG.info("mAP@0.5 95%% CI: [%.4f, %.4f] (%d bootstrap resamples)", ci["low"], ci["high"], ci["n"])
    LOG.info("Results: %s", RESULTS_DIR / f"eval_{tag}.json")
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help=".pt file or model name (e.g. yolo11n.pt)")
    p.add_argument("--data", default=None, help="data.yaml (default: processed project dataset)")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--tag", default=None, help="output name")
    p.add_argument("--coco-baseline", action="store_true",
                   help="treat weights as a COCO model and map its classes")
    p.add_argument("--limit", type=int)
    p.add_argument("--bootstrap", type=int, help="0 disables the bootstrap CI")
    p.add_argument("--predict-conf", type=float, help="low conf used for AP (default 0.001)")
    p.add_argument("--imgsz", type=int, help="inference size (default: eval.imgsz or train.imgsz)")
    p.add_argument("--tta", action="store_true", help="test-time augmentation (slower, +1-3 mAP)")
    p.add_argument("--device", default=None)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    cfg = load_config()
    data = Path(a.data) if a.data else (PROJECT_ROOT / "data" / "processed" /
                                        cfg["project"]["name"] / "data.yaml")
    if not data.is_absolute():
        data = PROJECT_ROOT / data
    evaluate(
        weights=a.weights, data_yaml=data, split=a.split, tag=a.tag,
        baseline=a.coco_baseline, limit=a.limit, bootstrap=a.bootstrap,
        predict_conf=a.predict_conf, device=a.device, imgsz=a.imgsz, tta=a.tta,
    )
