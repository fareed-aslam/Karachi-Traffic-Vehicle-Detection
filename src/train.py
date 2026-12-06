"""Fine-tune a pretrained YOLO model on the Karachi dataset.

The heavy lifting is done by Ultralytics; this wrapper adds everything the
project needs for a reproducible submission:
  * config-driven hyper-parameters,
  * a deterministic, timestamped run folder,
  * a copy of ``best.pt`` under ``models/`` with a stable name,
  * a machine-readable training summary for the report.

Usage
-----
    python -m src.train                       # full run from configs/karachi_vehicles.yaml
    python -m src.train --epochs 3 --imgsz 320 --batch 4 --tag smoke
    python -m src.train --model yolo11s.pt --epochs 120 --tag yolo11s

Colab: enable GPU (Runtime > Change runtime type > T4 GPU) first.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from .common import (
    MODELS_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RUNS_DIR,
    RESULTS_DIR,
    ensure_dir,
    load_config,
    setup_logger,
    set_seed,
    write_json,
)

LOG = setup_logger("train")


def resolve_data(data: str | None, cfg: dict) -> Path:
    if data:
        p = Path(data)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        return p
    return PROCESSED_DIR / cfg["project"]["name"] / "data.yaml"


def check_dataset(data_yaml: Path) -> dict:
    import yaml

    if not data_yaml.exists():
        raise SystemExit(
            f"Dataset config not found: {data_yaml}\n"
            "Run: python -m src.bootstrap_idd --limit 1200 && python -m src.prepare_dataset"
        )
    with open(data_yaml, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    root = Path(data.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = data_yaml.parent / root
    for split in ("train", "val"):
        entry = data.get(split)
        if not entry:
            raise SystemExit(f"data.yaml has no '{split}' entry")
        p = root / entry
        if not p.exists():
            raise SystemExit(f"'{split}' path does not exist: {p}")
        n = len(list(p.rglob("*.jpg"))) + len(list(p.rglob("*.png")))
        if n == 0:
            raise SystemExit(f"'{split}' split is empty: {p}")
        LOG.info("%-5s images: %d (%s)", split, n, p)
    return data


def main() -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", help="path to data.yaml")
    parser.add_argument("--model", default=None, help="pretrained checkpoint (default from config)")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--device", default=None, help="'' = auto, 'cpu', '0', '0,1'")
    parser.add_argument("--freeze", type=int, default=0, help="freeze first N layers (0 = none)")
    parser.add_argument("--cache", default=None, choices=["ram", "disk", "none"])
    parser.add_argument("--fraction", type=float, default=None,
                        help="train on a fraction of the dataset (benchmarks)")
    parser.add_argument("--lr0", type=float, default=None,
                        help="initial LR; use ~0.001 when warm-starting from a fine-tuned checkpoint")
    parser.add_argument("--lrf", type=float, default=None, help="final LR fraction")
    parser.add_argument("--no-val", action="store_true", help="skip per-epoch validation")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tag", default=None, help="run name (default: auto)")
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    args = parser.parse_args()

    cfg = load_config()
    tcfg = dict(cfg.get("train", {}))
    set_seed(int(tcfg.get("seed", 42)))

    data_yaml = resolve_data(args.data, cfg)
    check_dataset(data_yaml)

    model_name = args.model or tcfg.get("model", "yolo11n.pt")
    epochs = args.epochs or int(tcfg.get("epochs", 80))
    imgsz = args.imgsz or int(tcfg.get("imgsz", 640))
    batch = args.batch or int(tcfg.get("batch", 16))
    tag = args.tag or f"{Path(model_name).stem}_e{epochs}"

    from ultralytics import YOLO

    LOG.info("Model=%s epochs=%d imgsz=%d batch=%d data=%s", model_name, epochs, imgsz, batch, data_yaml)
    t0 = time.time()
    model = YOLO(model_name)

    train_kwargs = {
        "data": str(data_yaml),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "project": str(RUNS_DIR / "finetune"),
        "name": tag,
        "exist_ok": args.exist_ok,
        "seed": int(tcfg.get("seed", 42)),
        "deterministic": True,
        "patience": args.patience or int(tcfg.get("patience", 20)),
        "optimizer": tcfg.get("optimizer", "auto"),
        "lr0": float(tcfg.get("lr0", 0.01)),
        "lrf": float(tcfg.get("lrf", 0.01)),
        "warmup_epochs": float(tcfg.get("warmup_epochs", 3.0)),
        "weight_decay": float(tcfg.get("weight_decay", 0.0005)),
        "cos_lr": bool(tcfg.get("cos_lr", True)),
        "workers": args.workers if args.workers is not None else int(tcfg.get("workers", 4)),
        "cache": (args.cache if args.cache is not None else tcfg.get("cache", "disk")),
        "plots": bool(tcfg.get("plots", True)),
        "amp": not args.no_amp,
        "verbose": True,
        "save": True,
        "resume": args.resume,
        "val": not args.no_val,
    }
    if args.fraction is not None:
        train_kwargs["fraction"] = float(args.fraction)
    if args.lr0 is not None:
        train_kwargs["lr0"] = float(args.lr0)
    if args.lrf is not None:
        train_kwargs["lrf"] = float(args.lrf)
    if args.device is not None:
        train_kwargs["device"] = args.device
    if args.freeze:
        train_kwargs["freeze"] = args.freeze

    results = model.train(**train_kwargs)
    elapsed = time.time() - t0

    run_dir = Path(getattr(model.trainer, "save_dir", RUNS_DIR / "finetune" / tag))
    best = Path(getattr(model.trainer, "best", run_dir / "weights" / "best.pt"))
    last = Path(getattr(model.trainer, "last", run_dir / "weights" / "last.pt"))

    ensure_dir(MODELS_DIR)
    stable_best = MODELS_DIR / f"{tag}_best.pt"
    if best.exists():
        shutil.copy2(best, stable_best)
        LOG.info("Best weights copied to %s", stable_best)
    else:
        LOG.warning("best.pt not found in %s", run_dir)

    metrics = {}
    try:
        metrics = {k: float(v) for k, v in (model.trainer.metrics or {}).items()}
    except Exception:
        pass

    # Persist the per-epoch training curve next to the other results.
    epochs_csv = run_dir / "results.csv"
    best_epoch = None
    best_map50 = None
    epochs_run = None
    if epochs_csv.exists():
        dst_csv = RESULTS_DIR / f"train_{tag}_epochs.csv"
        ensure_dir(RESULTS_DIR)
        shutil.copy2(epochs_csv, dst_csv)
        try:
            import pandas as pd

            df = pd.read_csv(epochs_csv)
            df.columns = [c.strip() for c in df.columns]
            epochs_run = int(df["epoch"].max())
            if "metrics/mAP50(B)" in df.columns:
                idx = int(df["metrics/mAP50(B)"].idxmax())
                best_epoch = int(df.loc[idx, "epoch"])
                best_map50 = float(df.loc[idx, "metrics/mAP50(B)"])
            LOG.info("Per-epoch curve saved to %s (best epoch %s, mAP50 %.4f)",
                     dst_csv, best_epoch, best_map50 or 0.0)
        except Exception as exc:
            LOG.warning("Could not summarise %s: %s", epochs_csv, exc)
    else:
        dst_csv = None
        LOG.warning("results.csv not found in %s", run_dir)

    summary = {
        "tag": tag,
        "model": model_name,
        "data": str(data_yaml),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "freeze": args.freeze,
        "device": str(train_kwargs.get("device", "auto")),
        "duration_seconds": round(elapsed, 1),
        "duration_minutes": round(elapsed / 60, 1),
        "run_dir": str(run_dir),
        "best_weights": str(stable_best if stable_best.exists() else best),
        "last_weights": str(last),
        "final_metrics": metrics,
        "epochs_csv": str(dst_csv) if dst_csv else None,
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "best_map50": best_map50,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "params": getattr(model.model, "args", {}).get("model", "") if hasattr(model, "model") else "",
    }
    write_json(RESULTS_DIR / f"train_{tag}.json", summary)

    LOG.info("Training finished in %.1f min. Best weights: %s", elapsed / 60, summary["best_weights"])
    if metrics:
        LOG.info("Ultralytics val metrics: %s", json.dumps(metrics, indent=2))
    LOG.info("Next: python -m src.evaluate --weights %s --split test --tag %s",
             summary["best_weights"], tag)
    return stable_best


if __name__ == "__main__":
    main()
