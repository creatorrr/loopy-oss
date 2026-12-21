"""Locate hands directly in RGB, rescuing small hands with a pose-proposed crop."""

import argparse
import itertools
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

_detector = None


def detect(rgb, offset, scale):
    result = _detector.process(rgb)
    hands = []
    for marks, side in zip(
        result.multi_hand_landmarks or [], result.multi_handedness or [], strict=True
    ):
        points = np.array([(v.x, v.y, v.z) for v in marks.landmark]) * scale + offset
        # MediaPipe assumes mirrored webcam input; these camera pixels are unmirrored.
        slot = int(side.classification[0].label == "Left")
        hands.append((points, slot))
    return hands


def tracked(image, body, previous, tick):
    h, w = image.shape[:2]
    thumb = cv2.resize(image, (320, 240))
    hands = detect(cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB), np.zeros(3), np.ones(3))
    span = np.linalg.norm((body[1, :2] - body[2, :2]) * [w, h])
    for side in (0, 1):
        wrist = body[5 + side]
        if wrist[2] < 0.55 or span < 0.03 * w:
            continue
        if any(np.linalg.norm(hand[0, :2] - wrist[:2]) < 0.12 for hand, _ in hands):
            continue
        if len(hands) >= 2:
            break
        center = (wrist[:2] + 0.15 * (wrist[:2] - body[3 + side, :2])) * [w, h]
        size = round(np.clip(1.2 * span, 28, max(h, w) * 0.6))
        xy = np.rint(center - size / 2).astype(int)
        x, y = np.maximum(xy, 0)
        x1, y1 = np.minimum(xy + size, [w, h])
        if min(x1 - x, y1 - y) < 16:
            continue
        crop = cv2.resize(image[y:y1, x:x1], (160, 160))
        found = detect(
            cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
            [x / w, y / h, 0],
            [(x1 - x) / w, (y1 - y) / h, (x1 - x) / w],
        )
        if found:
            cand = min(found, key=lambda v: np.linalg.norm(v[0][0, :2] - wrist[:2]))
            if np.linalg.norm(cand[0][0, :2] - wrist[:2]) < min(0.16, 0.8 * span / w):
                if not any(
                    np.linalg.norm(hand[0, :2] - cand[0][0, :2]) < 0.05
                    for hand, _ in hands
                ):
                    hands.append(cand)

    def cost(slots):
        value = 0.0
        for slot, (hand, guess) in zip(slots, hands, strict=True):
            pos = hand[0, :2]
            if body[5 + slot, 2] > 0.55:
                value += 2 * np.linalg.norm(pos - body[5 + slot, :2])
            if tick - previous[slot][0] <= 3:
                value += np.linalg.norm(pos - previous[slot][1])
            value += 0.06 * (slot != guess)
        return value

    pts = np.full((2, 21, 3), np.nan, dtype=np.float32)
    for slot, (hand, _) in zip(
        min(itertools.permutations((0, 1), len(hands)), key=cost), hands, strict=True
    ):
        pts[slot] = hand
        previous[slot] = (tick, hand[0, :2])
    return pts


def extract(job):
    global _detector
    root, row = job
    dest = root / "hands" / row["cache"]
    if dest.exists():
        return
    if _detector is None:
        cv2.setNumThreads(1)
        _detector = mp.solutions.hands.Hands(
            static_image_mode=True,
            model_complexity=1,
            max_num_hands=2,
            min_detection_confidence=0.4,
        )
    with np.load(root / "features" / row["cache"]) as f:
        points = f["points"]
    cap = cv2.VideoCapture(row["path"])
    fps = cap.get(cv2.CAP_PROP_FPS)
    seq = []
    prev = [(-10, None), (-10, None)]
    for i in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
        ok, frame = cap.read()
        if not ok:
            raise ValueError(row["path"])
        t = len(seq)
        if i != round(t * fps / 8):
            continue
        seq.append(tracked(frame, points[t], prev, t))
        if len(seq) == len(points):
            break
    cap.release()
    if len(seq) != len(points):
        raise ValueError(row["path"])
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".part.npz")
    np.savez_compressed(tmp, joints=seq)
    tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("domains", nargs="+")
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    rows = json.loads((a.root / "manifest.json").read_text())
    jobs = [(a.root, r) for r in rows if r["domain"] in a.domains]
    with ProcessPoolExecutor(
        a.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for i, _ in enumerate(pool.map(extract, jobs, chunksize=2)):
            if i % 70 == 0:
                print(i + 1, len(rows), flush=True)
