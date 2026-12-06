"""Shared utilities: paths, config loading, logging, image and label I/O.

Every script in this project imports from here so that the project root,
the class ontology and the on-disk layout stay consistent.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import cv2
import numpy as np
import yaml

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "karachi_vehicles.yaml"

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
VIDEO_DIR = DATA_DIR / "videos"
MODELS_DIR = PROJECT_ROOT / "models"
RUNS_DIR = PROJECT_ROOT / "runs"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
GALLERY_DIR = REPORTS_DIR / "galleries"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def project_path(*parts: str | Path) -> Path:
    return PROJECT_ROOT.joinpath(*parts)


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
_CONFIG_CACHE: dict[str, dict] | None = None


def load_config(path: str | Path | None = None, force: bool = False) -> dict:
    """Load the project YAML config (cached).

    Relative paths are resolved against the project root.
    """
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None and not force and path is None:
        return _CONFIG_CACHE

    cfg_path = Path(path) if path is not None else CONFIG_PATH
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")

    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    if "classes" not in cfg or not cfg["classes"]:
        raise ValueError(f"{cfg_path} must define a non-empty 'classes' list")

    if path is None:
        _CONFIG_CACHE = cfg
    return cfg


def classes(cfg: dict | None = None) -> list[str]:
    cfg = cfg or load_config()
    return list(cfg["classes"])


def active_classes(cfg: dict | None = None) -> list[str]:
    """Classes this project actually detects and reports."""
    cfg = cfg or load_config()
    return list(cfg.get("active_classes") or cfg["classes"])


def active_class_ids(cfg: dict | None = None) -> list[int]:
    cfg = cfg or load_config()
    idx = class_index(cfg)
    return [idx[c] for c in active_classes(cfg)]


def class_index(cfg: dict | None = None) -> dict[str, int]:
    return {name: i for i, name in enumerate(classes(cfg))}


def display_name(name: str, cfg: dict | None = None) -> str:
    cfg = cfg or load_config()
    return (cfg.get("display_names") or {}).get(name, name)


# --------------------------------------------------------------------------- #
# JSON / YAML I/O
# --------------------------------------------------------------------------- #
def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: str | Path, obj: Any, indent: int = 2) -> Path:
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(to_jsonable(obj), fh, indent=indent, ensure_ascii=False)
    return p


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy / Path / tuple values into JSON-safe types."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def save_yaml(path: str | Path, obj: dict) -> Path:
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as fh:
        yaml.safe_dump(to_jsonable(obj), fh, sort_keys=False, allow_unicode=True)
    return p


# Alias for readability in callers that mirror read_yaml/write_yaml naming.
write_yaml = save_yaml


# --------------------------------------------------------------------------- #
# Logging / timing
# --------------------------------------------------------------------------- #
_FMT = "[%(asctime)s] %(levelname)-7s %(name)s | %(message)s"


def setup_logger(name: str = "karachi", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_FMT, datefmt="%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger


class Timer:
    """Context manager that records wall-clock seconds in ``.elapsed``."""

    def __init__(self) -> None:
        self.elapsed = 0.0

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed = time.perf_counter() - self._t0


def human_size(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num_bytes) < 1024.0:
            return f"{num_bytes:3.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} PB"


# --------------------------------------------------------------------------- #
# Seeding
# --------------------------------------------------------------------------- #
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:  # torch optional for pure-data scripts
        pass


# --------------------------------------------------------------------------- #
# Image / label I/O
# --------------------------------------------------------------------------- #
def iter_images(root: str | Path) -> Iterator[Path]:
    root = Path(root)
    if root.is_file():
        yield root
        return
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() in IMAGE_EXTS and p.is_file():
            yield p


def image_size(path: str | Path) -> tuple[int, int]:
    """Return (width, height) without decoding the full image."""
    with open(path, "rb") as fh:
        header = fh.read(32)
    # Fast path: PNG
    if header[:8] == b"\x89PNG\r\n\x1a\n":
        w = int.from_bytes(header[16:20], "big")
        h = int.from_bytes(header[20:24], "big")
        return w, h
    # Everything else (incl. JPEG): let OpenCV decode
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return int(img.shape[1]), int(img.shape[0])


def read_yolo_labels(path: str | Path) -> np.ndarray:
    """Read a YOLO label file -> (N, 5) float array [cls, cx, cy, w, h] normalized."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return np.zeros((0, 5), dtype=np.float32)
    rows: list[list[float]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) < 5:
                continue
            try:
                vals = [float(v) for v in parts[:5]]
            except ValueError:
                continue
            rows.append(vals)
    if not rows:
        return np.zeros((0, 5), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


def write_yolo_labels(path: str | Path, labels: Sequence[Sequence[float]]) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as fh:
        for row in labels:
            cls = int(row[0])
            cx, cy, w, h = (float(v) for v in row[1:5])
            fh.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
    return path


def yolo_to_xyxy(box: Sequence[float], width: int, height: int) -> np.ndarray:
    """[cx, cy, w, h] normalized -> [x1, y1, x2, y2] pixels."""
    cx, cy, bw, bh = box
    x1 = (cx - bw / 2.0) * width
    y1 = (cy - bh / 2.0) * height
    x2 = (cx + bw / 2.0) * width
    y2 = (cy + bh / 2.0) * height
    return np.array([x1, y1, x2, y2], dtype=np.float64)


def xyxy_to_yolo(box: Sequence[float], width: int, height: int) -> list[float]:
    """[x1, y1, x2, y2] pixels -> [cx, cy, w, h] normalized (clamped)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    x1 = max(0.0, min(x1, width))
    x2 = max(0.0, min(x2, width))
    y1 = max(0.0, min(y1, height))
    y2 = max(0.0, min(y2, height))
    if x2 <= x1 or y2 <= y1:
        return []
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    cx = (x1 + x2) / 2.0 / width
    cy = (y1 + y2) / 2.0 / height
    return [cx, cy, bw, bh]


def clamp_yolo_box(cx: float, cy: float, w: float, h: float) -> list[float] | None:
    """Clamp a normalized YOLO box to [0, 1]; return None if degenerate."""
    x1 = max(0.0, cx - w / 2.0)
    y1 = max(0.0, cy - h / 2.0)
    x2 = min(1.0, cx + w / 2.0)
    y2 = min(1.0, cy + h / 2.0)
    if x2 - x1 < 1e-4 or y2 - y1 < 1e-4:
        return None
    return [(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1]


# --------------------------------------------------------------------------- #
# Near-duplicate detection (dHash)
# --------------------------------------------------------------------------- #
def dhash(path: str | Path, size: int = 8) -> int:
    """Difference hash of an image as a 64-bit int."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    small = cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = np.packbits(diff.flatten())
    return int.from_bytes(bits.tobytes(), "big")


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def file_sha1(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Misc
# --------------------------------------------------------------------------- #
def slugify(text: str) -> str:
    text = str(text).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-") or "item"


def timestamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def fmt(value: float, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def relpath(path: str | Path) -> str:
    """Path relative to the project root, with forward slashes (for markdown)."""
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()
