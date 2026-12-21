"""Score the installed visual wave reader on room-disjoint camera composites."""

import argparse
import asyncio
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from loopy.perception.hand_wave import WaveReader


async def score(paths, weights, cache):
    detector = WaveReader(weights).detector
    await detector.start()
    rows = []
    try:
        for path, row in paths:
            reader = WaveReader(weights)
            capture = cv2.VideoCapture(str(path))
            first = None
            tick = 0
            points_by_frame, actor_visible = [], []
            if cache:
                with np.load(path.with_suffix(".npz")) as labels:
                    masks = np.unpackbits(labels["actor_mask"], axis=2)
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                if tick % 2 == 0:
                    stamp = tick / row["fps"]
                    points = await detector.detect(image, stamp)
                    if cache:
                        landmarks = np.asarray(points, dtype=np.float32)
                        owned = False
                        if landmarks.shape == (7, 3):
                            # The render mask is a training label. It never enters inference.
                            xy = (landmarks[:3, :2] * [320, 180]).astype(int)
                            in_view = ((xy >= 0) & (xy < [320, 180])).all(axis=1)
                            x, y = np.clip(xy, 0, [319, 179]).T
                            inside = masks[tick, y, x].astype(bool) & in_view
                            owned = inside[0] and inside[1:].any()
                        points_by_frame.append(
                            landmarks if landmarks.shape == (7, 3) else np.zeros((7, 3))
                        )
                        actor_visible.append(owned)
                    if reader.sample(points, stamp) and first is None:
                        first = stamp
                tick += 1
            capture.release()
            if tick != row["frames"]:
                raise ValueError(f"Incomplete clip {path}")
            if cache:
                dest = (cache / row["file"]).with_suffix(".npz")
                dest.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    dest, points=points_by_frame, actor_visible=actor_visible
                )
            rows.append(
                dict(
                    file=row["file"],
                    room=row["room"],
                    split=row["split"],
                    cue=row["clip_action"],
                    first_greeting_s=first,
                    **reader.status(),
                )
            )
    finally:
        await detector.close()
    return rows


def worker(job):
    paths, weights, cache = job
    cv2.setNumThreads(1)
    return asyncio.run(score(paths, weights, cache))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("clips", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--training-landmarks",
        type=Path,
        help="Cache all splits for a wave-readout fit",
    )
    a = p.parse_args()
    records = json.loads((a.clips / "clips.json").read_text())
    inputs = [
        (a.clips / r["file"], r)
        for r in records
        if r["split"] == "test" or a.training_landmarks
    ]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [
            r
            for group in pool.map(
                worker,
                [
                    (inputs[i :: a.workers], a.weights, a.training_landmarks)
                    for i in range(a.workers)
                ],
            )
            for r in group
        ]
    summary = {}
    for cue in sorted({r["cue"] for r in rows}):
        items = [r for r in rows if r["cue"] == cue and r["split"] == "test"]
        summary[cue] = dict(
            clips=len(items),
            with_landmarks=sum(r["landmark_windows"] > 0 for r in items),
            replied=sum(r["greetings"] > 0 for r in items),
        )
    a.output.write_text(json.dumps(dict(summary=summary, by_clip=rows), indent=2))
    print(summary, flush=True)
