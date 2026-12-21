"""Extract causal wrist crops from RGB for the v55 reader; supervision is clip-level."""

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

FPS = 8
SIZE = 32


def catalog(out, corpus, pilot):
    rows = []

    def add(path, domain, group, split, action, positive):
        rows.append(
            dict(
                path=str(path),
                domain=domain,
                group=group,
                split=split,
                action=action,
                positive=bool(positive),
                cache=f"{domain}/{path.parent.name}_{path.stem}.npz",
            )
        )

    for p in sorted((out / "utd").glob("*.avi")):
        a, s = map(int, re.match(r"a(\d+)_s(\d+)_", p.name).groups())
        split = "test" if s % 2 == 0 else "val" if s == 7 else "train"
        add(p, "utd", f"subject{s}", split, str(a), a == 3)
    for p in sorted((out / "natural").glob("*.mp4")):
        action, person = re.match(r"(.+)_p(\d+)_", p.stem).groups()
        person = int(person)
        split = "train" if person <= 14 else "val" if person <= 18 else "test"
        add(p, "natural", f"p{person:02}", split, action, action == "wave")
    for p in sorted((corpus / "actors").glob("*/*.avi")):
        person = int(p.name[6:8])
        add(
            p,
            "kth",
            p.name[:8],
            "train" if person <= 12 else "val" if person <= 15 else "test",
            p.parent.name,
            p.parent.name == "handwaving",
        )
    for r in json.loads((corpus / "social-clips/clips.json").read_text()):
        if r["file"].endswith("-2.mp4"):
            continue
        add(
            corpus / "social-clips" / r["file"],
            "atlas",
            str(r["actor"]),
            r["split"].replace("validation", "val"),
            r["clip_action"],
            r["clip_action"] == "handwaving",
        )
    for d in sorted((out / "renders").glob("*")) + [pilot / "clips"]:
        if not (d / "clips.json").exists():
            continue
        for r in json.loads((d / "clips.json").read_text()):
            split = (
                "pilot"
                if d.parent == pilot
                else "test"
                if d.name == "558"
                else "val"
                if d.name == "557"
                else "train"
            )
            add(
                d / r["file"],
                "kimodo",
                d.name,
                split,
                r["clip_action"],
                r["clip_action"] != "hold",
            )
    if len({r["cache"] for r in rows}) != len(rows):
        raise ValueError("Cache keys overlap")
    return rows


def hand_inputs(image, points):
    crops = np.zeros((2, SIZE, SIZE), np.uint8)
    body = np.zeros((2, 7), np.float32)
    if points is None:
        return crops, body
    xy, confidence = points[:, :2] * [320, 240], points[:, 2]
    span = np.linalg.norm(xy[11] - xy[12])
    if min(confidence[[0, 11, 12]]) < 0.4 or span < 6:
        return crops, body
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    for side in range(2):
        elbow, wrist = 13 + side, 15 + side
        if min(confidence[[wrist, elbow]]) < 0.45:
            continue
        # Extrapolate towards the palm, retaining the wrist and forearm for context.
        center = xy[wrist] + 0.19 * (xy[wrist] - xy[elbow])
        if np.any(center < 0) or np.any(center >= [320, 240]):
            continue
        edge = int(np.clip(span * 0.92, 18, 124))
        crop = cv2.getRectSubPix(gray, (edge, edge), tuple(center.astype(float)))
        crop = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        direction = -1 if side == 0 else 1
        crops[side] = crop[:, ::-1] if side == 0 else crop
        offsets = (xy[[wrist, elbow, 11 + side]] - xy[0]) / span
        offsets[:, 0] *= direction
        body[side] = [*offsets.flatten().clip(-5, 5), 1]
    return crops, body


_pose = None


def extract(job, max_ticks=40):
    global _pose
    row, folder = job
    dest = folder / row["cache"]
    if dest.exists():
        return
    cv2.setNumThreads(1)
    if _pose is None:
        _pose = mp.solutions.pose.Pose(
            static_image_mode=True, model_complexity=1, min_detection_confidence=0.4
        )
    video = cv2.VideoCapture(row["path"])
    fps = video.get(cv2.CAP_PROP_FPS)
    if not fps >= FPS:
        raise ValueError(row["path"])
    clips, poses, landmarks = [], [], []
    tick = 0
    # One sample per exposure. First five seconds of long KTH recordings keeps takes balanced.
    for i in range(int(video.get(cv2.CAP_PROP_FRAME_COUNT))):
        ok, image = video.read()
        if not ok:
            raise ValueError(f"Missing exposure in {row['path']}")
        if i != round(tick * fps / FPS):
            continue
        image = cv2.resize(image, (320, 240))
        detected = _pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).pose_landmarks
        points = (
            np.array(
                [(p.x, p.y, p.visibility) for p in detected.landmark], dtype=np.float32
            )
            if detected
            else None
        )
        c, b = hand_inputs(image, points)
        clips.append(c)
        poses.append(b)
        landmarks.append(
            points[[0, 11, 12, 13, 14, 15, 16]]
            if points is not None
            else np.zeros((7, 3))
        )
        tick += 1
        if tick == max_ticks:
            break
    video.release()
    if not tick:
        raise ValueError(row["path"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".partial.npz")
    np.savez_compressed(temp, crop=clips, body=poses, points=np.float32(landmarks))
    temp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "corpus", "pilot"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--source", nargs="+")
    a = p.parse_args()
    rows = catalog(a.out, a.corpus, a.pilot)
    if a.source:
        rows = [r for r in rows if r["domain"] in a.source]
    else:
        (a.out / "manifest.json").write_text(json.dumps(rows, indent=2))
    import multiprocessing

    with ProcessPoolExecutor(
        a.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for i, _ in enumerate(
            pool.map(extract, [(r, a.out / "features") for r in rows], chunksize=2)
        ):
            if i % 50 == 0:
                print(i + 1, len(rows), flush=True)
