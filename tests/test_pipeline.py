"""Checks for class mapping, box repair and grouped splitting.

Run:  python tests/test_pipeline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.classes import build_mapping, resolve  # noqa: E402
from src.common import clamp_yolo_box, load_config, xyxy_to_yolo, yolo_to_xyxy  # noqa: E402
from src.prepare_dataset import Record, split_groups  # noqa: E402


def test_aliases():
    assert resolve("autorickshaw") == "rickshaw"
    assert resolve("Auto Rickshaw") == "rickshaw"
    assert resolve("tuk-tuk") == "rickshaw"
    assert resolve("three wheeler") == "rickshaw"
    assert resolve("Bus/Coach") == "bus"
    assert resolve("motorbike") == "motorcycle"


def test_negatives():
    assert resolve("person") is None
    assert resolve("traffic light") is None
    assert resolve("car") is None
    assert resolve("some_unknown_class_xyz") is None


def test_explicit_mapping_wins():
    m = build_mapping(["weird_vehicle", "person"], explicit={"weird_vehicle": "bus"})
    assert m["weird_vehicle"] == "bus"
    assert m["person"] is None


def test_box_roundtrip():
    box = [100, 50, 300, 250]
    yolo = xyxy_to_yolo(box, 640, 480)
    back = yolo_to_xyxy(yolo, 640, 480)
    assert np.allclose(back, box, atol=1e-6)


def test_box_clamping():
    fixed = clamp_yolo_box(cx=0.95, cy=0.5, w=0.4, h=0.2)
    assert fixed is not None
    cx, cy, w, h = fixed
    assert 0 <= cx - w / 2 and cx + w / 2 <= 1.0
    assert clamp_yolo_box(0.5, 0.5, 0.0, 0.2) is None


def test_grouped_split_never_leaks():
    cfg = load_config()
    records = []
    for g in range(12):
        for i in range(5):
            records.append(Record(
                image=Path(f"clip{g}_frame{i}.jpg"),
                labels=[[0, 0.5, 0.5, 0.2, 0.2]],
                source="s", group=f"clip{g}", width=640, height=480,
            ))
    splits = split_groups(records, {"train": 0.7, "val": 0.2, "test": 0.1}, seed=42)
    seen: dict[str, str] = {}
    for split, recs in splits.items():
        for r in recs:
            if r.group in seen:
                assert seen[r.group] == split, f"group {r.group} leaked into {split}"
            seen[r.group] = split
    assert sum(len(v) for v in splits.values()) == len(records)
    assert all(len(v) > 0 for v in splits.values())


def test_pinned_test_groups():
    records = []
    for g in range(10):
        for i in range(3):
            records.append(Record(
                image=Path(f"clip{g}_frame{i}.jpg"),
                labels=[[0, 0.5, 0.5, 0.2, 0.2]],
                source="s", group=f"clip{g}", width=640, height=480,
            ))
    forced = {"clip0", "clip7"}
    splits = split_groups(records, {"train": 0.7, "val": 0.2, "test": 0.1}, seed=1,
                          forced_test_groups=forced)
    assert {r.group for r in splits["test"]} == forced
    assert not ({r.group for r in splits["train"]} & forced)
    assert not ({r.group for r in splits["val"]} & forced)
    assert sum(len(v) for v in splits.values()) == len(records)


def run_all() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"  PASS  {fn.__name__}")
    print(f"\n{len(tests)} pipeline tests passed.")


if __name__ == "__main__":
    run_all()
