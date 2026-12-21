"""Resample timestamped desk frames onto an 8 Hz clock and score recognizable wave events."""

import argparse
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import wave_crops
import wave_hands
from train_wave_events import FPS, measure, triggers
from train_wave_hands import scores, windows


def extract(take, root, name):
    frames = [
        json.loads(line) for line in (take / "frames.jsonl").read_text().splitlines()
    ]
    times = np.array([f["t"] for f in frames])
    if not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError("Expected a strictly increasing receipt clock")
    root.mkdir(exist_ok=True, parents=True)
    video = root / (name + ".avi")
    row = dict(path=str(video), cache=name + ".npz")
    for dest in [
        video,
        root / "features" / row["cache"],
        root / "hands" / row["cache"],
    ]:
        if dest.exists():
            raise FileExistsError(dest)
    chosen = []
    last = -1
    width = height = None
    writer = None
    try:
        for t in np.arange(0, times[-1] + 1e-8, 1 / FPS):
            # Match an exposure at or just before the decision. Encode black for a missed tick.
            i = int(times.searchsorted(t, side="right")) - 1
            fresh = i > last and i >= 0 and t - times[i] < 1 / FPS
            img = cv2.imread(str(take / frames[max(0, i)]["file"]))
            if img is None:
                raise IOError(take)
            if writer is None:
                height, width = img.shape[:2]
                writer = cv2.VideoWriter(
                    str(video), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (width, height)
                )
                if not writer.isOpened():
                    raise OSError(video)
            writer.write(img if fresh else np.zeros_like(img))
            chosen.append(dict(t_s=float(t), source_index=i if fresh else None))
            if fresh:
                last = i
    finally:
        if writer is not None:
            writer.release()
    (root / (name + "-clock.json")).write_text(json.dumps(chosen, indent=2))
    wave_crops.extract((row, root / "features"), max_ticks=None)
    wave_hands.extract((root, row))
    print(
        name,
        len(frames),
        "native exposures;",
        len(chosen),
        "reader ticks;",
        sum(t["source_index"] is None for t in chosen),
        "missing",
    )


def compare(root, name, fits, names):
    intervals = json.loads((root / (name + "-intervals.json")).read_text())
    bag = windows(root, {"cache": name + ".npz"})
    if any(not 0 <= lo <= hi < bag[2] for lo, hi in intervals):
        raise ValueError("Interval lies outside the recording")
    out = {}
    for model_name in names:
        ckpt = joblib.load(fits / (model_name + ".joblib"))
        seq = scores(ckpt["model"], bag)
        m = measure(
            [({"positive": bool(intervals)}, intervals, seq)], ckpt["threshold"]
        )
        cue = triggers(seq, ckpt["threshold"])
        out[model_name] = dict(
            **m,
            cues_s=[t / FPS for t in cue],
            false_per_recorded_min=m["false"] / m["scored_minutes"],
            trace=[float(s) if s >= 0 else None for s in seq],
        )
    (root / (name + "-scores.json")).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    e = sub.add_parser("extract")
    e.add_argument("take", type=Path)
    e.add_argument("root", type=Path)
    e.add_argument("name", choices=["fit", "acceptance"])
    s = sub.add_parser("score")
    s.add_argument("root", type=Path)
    s.add_argument("name", choices=["fit", "acceptance"])
    s.add_argument("fits", type=Path)
    s.add_argument("models", nargs="+")
    a = p.parse_args()
    if a.action == "extract":
        extract(a.take, a.root, a.name)
    else:
        compare(a.root, a.name, a.fits, a.models)
