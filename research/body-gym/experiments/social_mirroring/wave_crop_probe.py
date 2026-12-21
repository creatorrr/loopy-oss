"""Replay a diagnostic crop correction on visually marked public wave misses and controls."""

import argparse
import json
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
from train_wave_hands import scores, windows

# Tick, palm center x/y, normalized to unmirrored RGB. Interpolate only inside the marks.
# Width and height are a fraction of the frame, held fixed per clip.
MARKS = {
    "wave_p19_01": (
        0.55,
        0.76,
        [
            (8, 0.30, 0.71),
            (10, 0.18, 0.84),
            (12, 0.31, 0.73),
            (14, 0.19, 0.85),
            (16, 0.32, 0.72),
            (18, 0.18, 0.85),
            (20, 0.23, 0.83),
        ],
    ),
    "wave_p20_01": (
        0.42,
        0.68,
        [
            (8, 0.43, 0.44),
            (10, 0.40, 0.37),
            (12, 0.33, 0.39),
            (14, 0.40, 0.37),
            (16, 0.40, 0.36),
        ],
    ),
    "wave_p23_01": (
        0.37,
        0.49,
        [
            (0, 0.35, 0.46),
            (2, 0.36, 0.31),
            (4, 0.34, 0.25),
            (6, 0.28, 0.24),
            (8, 0.35, 0.28),
            (10, 0.28, 0.23),
            (12, 0.41, 0.30),
            (14, 0.27, 0.22),
            (16, 0.41, 0.29),
        ],
    ),
    "wave_p24_01": (
        0.57,
        0.91,
        [
            (8, 0.75, 0.71),
            (10, 0.82, 0.66),
            (12, 0.83, 0.69),
            (14, 0.85, 0.67),
            (16, 0.86, 0.70),
            (18, 0.89, 0.72),
        ],
    ),
    "raised_hand_p19_01": (
        0.51,
        0.75,
        [
            (6, 0.24, 0.57),
            (8, 0.33, 0.39),
            (10, 0.34, 0.40),
            (12, 0.34, 0.42),
            (14, 0.31, 0.65),
        ],
    ),
    "raised_hand_p20_01": (
        0.42,
        0.68,
        [
            (4, 0.39, 0.57),
            (6, 0.36, 0.33),
            (8, 0.36, 0.28),
            (10, 0.39, 0.26),
            (12, 0.41, 0.25),
            (14, 0.42, 0.24),
            (16, 0.42, 0.24),
            (18, 0.42, 0.24),
        ],
    ),
    "raised_hand_p23_01": (
        0.36,
        0.50,
        [(4, 0.22, 0.22), (6, 0.26, 0.13), (8, 0.27, 0.13), (10, 0.27, 0.13)],
    ),
    "raised_hand_p24_01": (
        0.57,
        0.91,
        [(10, 0.84, 0.73), (12, 0.85, 0.61), (14, 0.85, 0.56), (16, 0.88, 0.58)],
    ),
    "raised_hand_p22_05": (
        0.38,
        0.64,
        [
            (0, 0.23, 0.33),
            (2, 0.23, 0.34),
            (4, 0.35, 0.51),
            (6, 0.36, 0.57),
            (8, 0.22, 0.33),
            (10, 0.21, 0.32),
            (12, 0.23, 0.34),
            (14, 0.36, 0.53),
            (16, 0.29, 0.45),
            (18, 0.20, 0.34),
            (20, 0.20, 0.34),
            (22, 0.34, 0.47),
            (24, 0.37, 0.57),
            (26, 0.22, 0.34),
            (28, 0.21, 0.34),
            (30, 0.28, 0.44),
        ],
    ),
}


def probe(src, media, out, normalize=False):
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "features").exists():
        (out / "features").symlink_to(
            (src / "features").resolve(), target_is_directory=True
        )
    (out / "hands/natural").mkdir(exist_ok=True, parents=True)
    saved = joblib.load(src / "clean/checkpoints/hand-first-real-255.joblib")
    results = []
    with mp.solutions.hands.Hands(
        static_image_mode=True,
        model_complexity=1,
        max_num_hands=1,
        min_detection_confidence=0.4,
    ) as detector:
        for name, (bw, bh, keys) in MARKS.items():
            stem = name + "_full_body"
            row = {"cache": f"natural/natural_{stem}.npz"}
            with np.load(src / "hands" / row["cache"]) as f:
                joints = f["joints"].copy()
            cap = cv2.VideoCapture(str(media / (stem + ".mp4")))
            if not cap.isOpened():
                raise ValueError(stem)
            fps = cap.get(cv2.CAP_PROP_FPS)
            tt, xx, yy = np.array(keys).T
            added = 0
            for t in range(keys[0][0], min(keys[-1][0] + 1, len(joints))):
                cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * fps / 8))
                ok, img = cap.read()
                if not ok:
                    raise ValueError((stem, t))
                h, w = img.shape[:2]
                cx, cy = np.interp(t, tt, xx), np.interp(t, tt, yy)
                x, x1 = (np.clip([cx - bw / 2, cx + bw / 2], 0, 1) * w).astype(int)
                y, y1 = (np.clip([cy - bh / 2, cy + bh / 2], 0, 1) * h).astype(int)
                rgb = cv2.cvtColor(img[y:y1, x:x1], cv2.COLOR_BGR2RGB)
                if normalize:
                    low, high = np.percentile(rgb, [2, 98], axis=(0, 1))
                    rgb = np.clip(
                        (rgb - low) * 255 / np.maximum(high - low, 1), 0, 255
                    ).astype(np.uint8)
                result = detector.process(rgb)
                if not result.multi_hand_landmarks:
                    continue
                hand = np.array(
                    [(p.x, p.y, p.z) for p in result.multi_hand_landmarks[0].landmark]
                )
                hand = hand * [(x1 - x) / w, (y1 - y) / h, (x1 - x) / w] + [
                    x / w,
                    y / h,
                    0,
                ]
                dist = np.linalg.norm(joints[t, :, 0, :2] - hand[0, :2], axis=1)
                slot = int(result.multi_handedness[0].classification[0].label == "Left")
                if np.any(dist < 0.18):
                    slot = int(np.nanargmin(dist))
                joints[t, slot] = hand
                added += 1
            cap.release()
            np.savez_compressed(out / "hands" / row["cache"], joints=joints)
            entry = {"clip": name, "successful_crop_detections": added}
            for source, key in [(src, "original"), (out, "manual_crop")]:
                s = scores(saved["model"], windows(source, row))
                entry[key] = {
                    "usable_ticks": int((s >= 0).sum()),
                    "peak": float(s.max()),
                    "hit": bool((s >= saved["threshold"]).any()),
                }
            results.append(entry)
    (out / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["source", "media", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument(
        "--normalize",
        action="store_true",
        help="Stretch each RGB channel inside the marked crop",
    )
    a = p.parse_args()
    probe(a.source, a.media, a.out, a.normalize)
