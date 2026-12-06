"""Privacy filters: blur faces (and optionally number plates) before sharing.

The project proposal commits to blurring faces and plates before upload. This
module is used by the demo and by the frame-extraction script.

Face detection tries, in order:
  1. OpenCV Haar cascade (OpenCV 4.x),
  2. OpenCV DNN SSD face detector (res10), auto-downloaded once to ``models/``.
If neither is available (offline and OpenCV 5 without objdetect), the function
warns and returns the image unchanged instead of pretending it blurred anything.

Plate blur accepts any YOLO plate detector via ``--plate-weights``; no plate
model ships with the repo, so the default is a documented no-op.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .common import MODELS_DIR, setup_logger

LOG = setup_logger("privacy")

_PROTOTXT_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/"
    "samples/dnn/face_detector/deploy.prototxt"
)
_CAFFEMODEL_URL = (
    "https://github.com/opencv/opencv_3rdparty/raw/"
    "dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
)

_FACE_CASCADE = None
_DNN_NET = None
_DNN_FAILED = False
_HAAR_FAILED = False


# --------------------------------------------------------------------------- #
# Face detection backends
# --------------------------------------------------------------------------- #
def _haar():
    global _FACE_CASCADE, _HAAR_FAILED
    if _FACE_CASCADE is not None or _HAAR_FAILED:
        return _FACE_CASCADE
    cls = getattr(cv2, "CascadeClassifier", None)
    if cls is None:
        _HAAR_FAILED = True
        return None
    data_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
    if not data_dir:
        _HAAR_FAILED = True
        return None
    path = Path(data_dir) / "haarcascade_frontalface_default.xml"
    if not path.exists():
        _HAAR_FAILED = True
        return None
    cascade = cls(str(path))
    if cascade.empty():
        _HAAR_FAILED = True
        return None
    _FACE_CASCADE = cascade
    return cascade


def _download(url: str, dst: Path) -> bool:
    if dst.exists() and dst.stat().st_size > 1024:
        return True
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "karachi-dlp/0.1"})
        with urllib.request.urlopen(req, timeout=90) as resp:
            dst.write_bytes(resp.read())
        return dst.stat().st_size > 1024
    except Exception as exc:
        LOG.warning("Could not download %s (%s)", dst.name, exc)
        return False


def _dnn():
    global _DNN_NET, _DNN_FAILED
    if _DNN_NET is not None or _DNN_FAILED:
        return _DNN_NET
    if not hasattr(cv2, "dnn"):
        _DNN_FAILED = True
        return None
    d = MODELS_DIR / "face_detector"
    proto = d / "deploy.prototxt"
    model = d / "res10_300x300_ssd_iter_140000.caffemodel"
    if not (_download(_PROTOTXT_URL, proto) and _download(_CAFFEMODEL_URL, model)):
        _DNN_FAILED = True
        return None
    try:
        _DNN_NET = cv2.dnn.readNetFromCaffe(str(proto), str(model))
    except Exception as exc:
        LOG.warning("DNN face detector failed to load: %s", exc)
        _DNN_FAILED = True
    return _DNN_NET


def detect_faces(img: np.ndarray, score_threshold: float = 0.5) -> list[tuple[int, int, int, int]]:
    """Return face boxes as (x1, y1, x2, y2)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cascade = _haar()
    if cascade is not None:
        # Detect on a downscaled copy: Haar at 1080p takes seconds per frame.
        scale = min(1.0, 640.0 / max(gray.shape[1], 1))
        small = gray if scale >= 1.0 else cv2.resize(
            gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
        faces = cascade.detectMultiScale(small, scaleFactor=1.08, minNeighbors=5,
                                         minSize=(20, 20))
        inv = 1.0 / scale
        return [(int(x * inv), int(y * inv), int((x + w) * inv), int((y + h) * inv))
                for x, y, w, h in faces]

    net = _dnn()
    if net is None:
        return []
    h, w = img.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(img, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0)
    )
    net.setInput(blob)
    det = net.forward()
    out = []
    for i in range(det.shape[2]):
        score = float(det[0, 0, i, 2])
        if score < score_threshold:
            continue
        box = det[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype(int)
        if x2 - x1 >= 8 and y2 - y1 >= 8:
            out.append((x1, y1, x2, y2))
    return out


# --------------------------------------------------------------------------- #
# Blurring
# --------------------------------------------------------------------------- #
def _blur_regions(img: np.ndarray, boxes, strength: int = 31) -> np.ndarray:
    out = img.copy()
    k = strength if strength % 2 == 1 else strength + 1
    for x1, y1, x2, y2 in boxes:
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(out.shape[1], int(x2)), min(out.shape[0], int(y2))
        if x2 <= x1 or y2 <= y1:
            continue
        out[y1:y2, x1:x2] = cv2.GaussianBlur(out[y1:y2, x1:x2], (k, k), 0)
    return out


def blur_faces(img: np.ndarray, strength: int = 31) -> tuple[np.ndarray, int]:
    """Blur every detected face. Returns (image, n_faces_blurred)."""
    boxes = detect_faces(img)
    if not boxes:
        return img, 0
    padded = []
    h, w = img.shape[:2]
    for x1, y1, x2, y2 in boxes:
        pad = int(0.15 * max(x2 - x1, y2 - y1))
        padded.append((max(0, x1 - pad), max(0, y1 - pad),
                       min(w, x2 + pad), min(h, y2 + pad)))
    return _blur_regions(img, padded, strength), len(padded)


def blur_boxes(img: np.ndarray, boxes: list[tuple[int, int, int, int]],
               strength: int = 31) -> np.ndarray:
    return _blur_regions(img, boxes, strength)


def blur_plates(img: np.ndarray, weights: str | Path, conf: float = 0.35,
                device: str | None = None) -> tuple[np.ndarray, int]:
    """Blur number plates using a user-supplied YOLO plate model.

    Plate detection is not part of this project's ontology, so no model ships
    with the repo. Pass any YOLO checkpoint whose classes include a plate class.
    """
    from ultralytics import YOLO

    model = YOLO(str(weights))
    res = model.predict(img, conf=conf, verbose=False, device=device)[0]
    boxes = []
    if res.boxes is not None:
        for xyxy, cls in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy()):
            name = str(res.names.get(int(cls), "")).lower()
            if "plate" in name or "licen" in name:
                boxes.append(tuple(int(v) for v in xyxy))
    return blur_boxes(img, boxes), len(boxes)
