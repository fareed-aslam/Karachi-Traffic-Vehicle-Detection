"""Extract clean, diverse frames from your own road videos.

This is the first step of the "our own Karachi data" half of the project:
shoot 5-10 short clips at different locations/times, then run this once per
session. It rejects blurry and near-duplicate frames so annotation time is not
wasted on unusable images.

Usage
-----
    python -m src.extract_frames --videos data/videos --out khi_ahad_01 \
        --every 1.5 --collector "Abdul Ahad" --location "Shahrah-e-Faisal" \
        --blur-faces

    python -m src.extract_frames --videos clip1.mp4 clip2.mp4 --out khi_moksh_01 \
        --collector "Moksh Kumar" --location "Gulshan" --max-width 1280

Output: data/raw/<out>/{images,labels}/ + source.yaml + frames_manifest.csv
Annotate the images (Roboflow/CVAT), then export the labels back into
``data/raw/<out>/labels`` in canonical class ids and run src.prepare_dataset.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from .common import (
    RAW_DIR,
    VIDEO_DIR,
    VIDEO_EXTS,
    dhash,
    ensure_dir,
    hamming,
    load_config,
    setup_logger,
    write_yaml,
)
from .privacy import blur_faces

LOG = setup_logger("frames")


def list_videos(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            out.extend(sorted(x for x in p.rglob("*") if x.suffix.lower() in VIDEO_EXTS))
        elif p.suffix.lower() in VIDEO_EXTS and p.exists():
            out.append(p)
        else:
            # Allow a folder of clips to be passed as several names
            candidate = VIDEO_DIR / raw
            if candidate.is_dir():
                out.extend(sorted(x for x in candidate.rglob("*") if x.suffix.lower() in VIDEO_EXTS))
    return out


def extract(
    videos: list[Path],
    out_name: str,
    every_seconds: float = 1.5,
    max_frames_per_video: int = 400,
    min_brightness: float = 35.0,
    min_sharpness: float = 45.0,
    dedupe_hamming: int = 6,
    max_width: int = 1280,
    jpeg_quality: int = 92,
    do_blur_faces: bool = False,
    collector: str = "",
    location: str = "",
    notes: str = "",
) -> Path:
    cfg = load_config()
    class_names = list(cfg["classes"])
    out_dir = RAW_DIR / out_name
    img_dir = ensure_dir(out_dir / "images")
    ensure_dir(out_dir / "labels")

    manifest: list[dict] = []
    total_kept = 0
    for video in videos:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            LOG.warning("cannot open %s", video)
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(round(fps * every_seconds)))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        LOG.info("%s: %.1f fps, ~%d frames, sampling every %d frames",
                 video.name, fps, n_frames, step)

        idx = 0
        kept_here = 0
        last_hash: int | None = None
        while kept_here < max_frames_per_video:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step != 0:
                idx += 1
                continue
            idx += 1

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness = float(gray.mean())
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if brightness < min_brightness or sharpness < min_sharpness:
                continue

            if max_width and frame.shape[1] > max_width:
                scale = max_width / frame.shape[1]
                frame = cv2.resize(frame, (max_width, int(round(frame.shape[0] * scale))),
                                   interpolation=cv2.INTER_AREA)

            h = dhash(frame, size=8)
            if last_hash is not None and hamming(h, last_hash) <= dedupe_hamming:
                continue
            last_hash = h

            if do_blur_faces:
                frame, _ = blur_faces(frame)

            name = f"{video.stem}__f{idx:06d}.jpg"
            path = img_dir / name
            cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
            manifest.append({
                "image": name,
                "video": video.name,
                "frame_index": idx,
                "timestamp_s": round(idx / fps, 2),
                "brightness": round(brightness, 1),
                "sharpness": round(sharpness, 1),
                "width": frame.shape[1],
                "height": frame.shape[0],
                "collector": collector,
                "location": location,
            })
            kept_here += 1
        cap.release()
        total_kept += kept_here
        LOG.info("  kept %d frames from %s", kept_here, video.name)

    if not manifest:
        raise SystemExit("No frames passed the quality filters. Lower --min-sharpness or --min-brightness.")

    with open(out_dir / "frames_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(manifest[0].keys()))
        writer.writeheader()
        writer.writerows(manifest)

    write_yaml(out_dir / "source.yaml", {
        "name": out_name,
        "origin": "Collected by the project team with phone cameras on Karachi public roads.",
        "license": "Own work, course use only.",
        "url": "",
        "citation": "",
        "classes": class_names,
        "mapping": {},
        "label_space": "canonical",
        "group_regex": r"^(?P<group>.+?)__f\d+$",
        "collector": collector,
        "location": location,
        "notes": notes,
        "collected": time.strftime("%Y-%m-%d"),
    })

    LOG.info("Wrote %d frames to %s", total_kept, img_dir)
    LOG.info("Next: annotate %s, export YOLO labels to %s, then run src.prepare_dataset",
             img_dir, out_dir / "labels")
    return out_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", nargs="+", required=True, help="files or folders")
    p.add_argument("--out", required=True, help="source name under data/raw/")
    p.add_argument("--every", type=float, default=1.5, help="seconds between sampled frames")
    p.add_argument("--max-frames-per-video", type=int, default=400)
    p.add_argument("--min-brightness", type=float, default=35.0)
    p.add_argument("--min-sharpness", type=float, default=45.0)
    p.add_argument("--dedupe-hamming", type=int, default=6)
    p.add_argument("--max-width", type=int, default=1280)
    p.add_argument("--collector", default="")
    p.add_argument("--location", default="")
    p.add_argument("--notes", default="")
    p.add_argument("--blur-faces", action="store_true", help="blur faces before saving (recommended)")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    vids = list_videos(a.videos)
    if not vids:
        raise SystemExit(f"No videos found in: {a.videos}")
    extract(vids, a.out, every_seconds=a.every, max_frames_per_video=a.max_frames_per_video,
            min_brightness=a.min_brightness, min_sharpness=a.min_sharpness,
            dedupe_hamming=a.dedupe_hamming, max_width=a.max_width,
            do_blur_faces=a.blur_faces, collector=a.collector,
            location=a.location, notes=a.notes)
