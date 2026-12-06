"""Gradio demo: upload an image (or use the webcam) and see local-vehicle detections.

Usage
-----
    python -m src.app --weights models/best.pt
    python -m src.app --weights models/best.pt --share      # public Colab link
    python -m src.app --weights models/best.pt --port 7861

The demo only draws detections; it does not make enforcement decisions. Faces
are blurred by default, per the project's ethics commitments.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .common import (
    MODELS_DIR,
    PROJECT_ROOT,
    active_classes,
    classes,
    display_name,
    load_config,
    setup_logger,
)
from .privacy import blur_faces, blur_plates

LOG = setup_logger("demo")

PALETTE = {
    "rickshaw": (0, 200, 255),
    "bus": (200, 0, 200),
    "motorcycle": (255, 80, 80),
}
FALLBACK_COLORS = [(0, 200, 255), (200, 0, 200), (255, 80, 80)]


def color_for(name: str, idx: int) -> tuple[int, int, int]:
    return PALETTE.get(name, FALLBACK_COLORS[idx % len(FALLBACK_COLORS)])


def draw(img: np.ndarray, boxes, names: dict[int, str], class_names: list[str]) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    scale = float(np.clip(w / 1200.0, 0.5, 1.1))
    thick = max(2, int(round(w / 800)))
    for xyxy, cls, score in boxes:
        x1, y1, x2, y2 = (int(v) for v in xyxy)
        name = names.get(int(cls), str(cls))
        color = color_for(name, int(cls))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        label = f"{display_name(name)} {score:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        ty = max(y1, th + 8)
        cv2.rectangle(out, (x1, ty - th - 8), (x1 + tw + 8, ty + base), color, -1)
        cv2.putText(out, label, (x1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (20, 20, 20), thick, cv2.LINE_AA)
    return out


def build(weights: Path, imgsz: int, default_conf: float, default_iou: float,
          device: str | None, blur_faces_on: bool, plate_weights: str | None,
          examples: list[str] | None):
    import gradio as gr
    from ultralytics import YOLO

    cfg = load_config()
    class_names = active_classes(cfg)
    LOG.info("Loading weights: %s", weights)
    model = YOLO(str(weights))
    model_names = {int(k): str(v) for k, v in (model.names or {}).items()}
    model_names = {k: v for k, v in model_names.items() if v in class_names}
    if not model_names:
        raise SystemExit("No active project class found in this checkpoint's label map.")

    def detect(image_path, conf, iou, do_blur_faces, do_blur_plates):
        if not image_path:
            return None, "Upload an image or take a webcam photo to start.", []
        img = cv2.imread(str(image_path))
        if img is None:
            return None, "Could not read that image file.", []

        t0 = time.perf_counter()
        res = model.predict(img, imgsz=imgsz, conf=float(conf), iou=float(iou),
                            verbose=False, device=device)[0]
        elapsed = (time.perf_counter() - t0) * 1000

        raw = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.detach().cpu().numpy()
            cls = res.boxes.cls.detach().cpu().numpy().astype(int)
            sc = res.boxes.conf.detach().cpu().numpy()
            raw = [t for t in zip(xyxy, cls, sc) if model_names.get(int(t[1])) in class_names]

        shown = draw(img, raw, model_names, class_names)

        if do_blur_faces or blur_faces_on:
            shown, n_faces = blur_faces(shown)
        else:
            n_faces = 0
        n_plates = 0
        if do_blur_plates and plate_weights:
            shown, n_plates = blur_plates(shown, plate_weights, device=device)
        elif do_blur_plates and not plate_weights:
            LOG.warning("Plate blur requested but no --plate-weights supplied.")

        counts = Counter(model_names.get(int(c), str(int(c))) for _, c, _ in raw)
        if counts:
            rows = "\n".join(
                f"| {display_name(k)} | {v} |" for k, v in counts.most_common()
            )
            summary = (
                f"**{len(raw)} vehicle{'s' if len(raw) != 1 else ''} detected** in {elapsed:.0f} ms\n\n"
                f"| Class | Count |\n|---|---|\n{rows}\n\n"
                f"*Faces blurred: {n_faces}*" + (f" | *Plates blurred: {n_plates}*" if n_plates else "")
            )
        else:
            summary = f"No local vehicles above confidence {float(conf):.2f} ({elapsed:.0f} ms)."

        table = [
            [display_name(model_names.get(int(c), str(int(c)))), round(float(s), 3),
             int(b[0]), int(b[1]), int(b[2]), int(b[3])]
            for b, c, s in sorted(raw, key=lambda x: -x[2])
        ]
        return cv2.cvtColor(shown, cv2.COLOR_BGR2RGB), summary, table

    with gr.Blocks(title="Karachi Traffic Vehicle Detection") as demo:
        gr.Markdown(
            "# Karachi Traffic Vehicle Detection\n"
            "Fine-tuned YOLO for **rickshaw, bus/coach and motorcycle**.\n\n"
            "Upload a road photo or use your webcam. Detections are probabilistic - "
            "not for enforcement or surveillance."
        )
        with gr.Row():
            with gr.Column(scale=1):
                image_in = gr.Image(type="filepath", label="Input image")
                conf = gr.Slider(0.05, 0.9, value=default_conf, step=0.05, label="Confidence threshold")
                iou = gr.Slider(0.1, 0.9, value=default_iou, step=0.05, label="NMS IoU")
                do_faces = gr.Checkbox(value=blur_faces_on, label="Blur faces (privacy)")
                do_plates = gr.Checkbox(value=False, label="Blur number plates (needs plate model)")
                run = gr.Button("Detect", variant="primary")
            with gr.Column(scale=1):
                image_out = gr.Image(type="numpy", label="Detections")
                summary = gr.Markdown("Upload an image to start.")
                table = gr.Dataframe(
                    headers=["Class", "Confidence", "x1", "y1", "x2", "y2"],
                    label="Detections", wrap=True,
                )
        run.click(detect, inputs=[image_in, conf, iou, do_faces, do_plates],
                  outputs=[image_out, summary, table])
        image_in.change(detect, inputs=[image_in, conf, iou, do_faces, do_plates],
                        outputs=[image_out, summary, table])
        if examples:
            gr.Examples(examples=examples, inputs=[image_in])

    return demo


def parse_args() -> argparse.Namespace:
    cfg = load_config()
    dcfg = cfg.get("demo", {})
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default=str(MODELS_DIR / "best.pt"))
    p.add_argument("--imgsz", type=int, default=int(dcfg.get("imgsz", 640)))
    p.add_argument("--conf", type=float, default=float(dcfg.get("conf", 0.25)))
    p.add_argument("--iou", type=float, default=float(dcfg.get("iou", 0.45)))
    p.add_argument("--device", default=None)
    p.add_argument("--plate-weights", default=None)
    p.add_argument("--no-face-blur", action="store_true")
    p.add_argument("--share", action="store_true", help="create a public Gradio link")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--host", default="127.0.0.1")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    weights = Path(a.weights)
    if not weights.is_absolute():
        weights = PROJECT_ROOT / weights
    if not weights.exists():
        alt = MODELS_DIR / "smoke_best.pt"
        raise SystemExit(
            f"Weights not found: {weights}\n"
            f"Train first (python -m src.train) or pass --weights. "
            + (f"A smoke-test model exists at {alt}." if alt.exists() else "")
        )

    examples: list[str] = []
    ex_dir = PROJECT_ROOT / "data" / "processed" / load_config()["project"]["name"] / "images" / "test"
    if ex_dir.exists():
        examples = [str(p) for p in sorted(ex_dir.glob("*.jpg"))[:6]]

    demo = build(weights, a.imgsz, a.conf, a.iou, a.device,
                 not a.no_face_blur, a.plate_weights, examples)
    demo.launch(server_name=a.host, server_port=a.port, share=a.share)
