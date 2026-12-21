"""Check hand visibility and finger curl against SOMA labels on the paired pilot."""

import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

JOINTS = ["RightHand"] + [
    f"RightHand{digit}End" for digit in ("Thumb", "Index", "Middle", "Ring", "Pinky")
]
INDICES = [0, 4, 8, 12, 16, 20]


def probe(clips, row):
    path = clips / row["file"]
    with np.load(path.with_suffix(".npz")) as labels:
        ids = [labels["joint_names"].tolist().index(name) for name in JOINTS]
        truth = labels["joints_px"][:, ids]
    capture = cv2.VideoCapture(str(path))
    found = []
    tip_errors = []
    span = np.full(len(truth), np.nan)
    with mp.solutions.hands.Hands(max_num_hands=2, model_complexity=1) as reader:
        for i, target in enumerate(truth):
            ok, image = capture.read()
            if not ok:
                raise ValueError(f"Missing frame {i} of {path}")
            predictions = (
                reader.process(
                    cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                ).multi_hand_landmarks
                or []
            )
            # Ground truth is used only after inference to identify the correct hand.
            hands = [
                np.array([(h.landmark[j].x, h.landmark[j].y) for j in INDICES])
                * [image.shape[1], image.shape[0]]
                for h in predictions
            ]
            if hands:
                hand = min(hands, key=lambda h: np.linalg.norm(h[0] - target[0]))
                if np.linalg.norm(hand[0] - target[0]) < 12:
                    found.append(i)
                    tip_errors.extend(np.linalg.norm(hand[1:] - target[1:], axis=1))
                    span[i] = np.linalg.norm(hand[2:] - hand[0], axis=1).mean()
    capture.release()
    return dict(
        frames=len(truth),
        wrist_within_12px=len(found),
        median_tip_error_px=round(float(np.median(tip_errors)), 2) if found else None,
    ), span


def main(clips, outfile):
    metrics, spans = {}, {}
    for row in json.loads((clips / "clips.json").read_text()):
        name = Path(row["file"]).stem
        metrics[name], spans[name] = probe(clips, row)
    pairs = {}
    # Peak authored flexion occurs at integer seconds 1, 2 and 3, open hand at half seconds.
    # Include adjacent eighth-second exposures to tolerate occasional missing tracks.
    time = np.arange(32) / 8
    flex = np.sin(np.pi * (time - 0.5)) ** 2
    active = (time >= 0.5) & (time <= 3.5)
    for camera in ("steady", "turning"):
        delta = spans["finger-" + camera] - spans["hold-" + camera]
        matched = active & np.isfinite(delta)
        pairs[camera] = {}
        for label, mask in [("curled", flex >= 0.85), ("extended", flex <= 0.15)]:
            samples = delta[matched & mask]
            pairs[camera][label] = dict(
                frames=len(samples),
                median_span_change_px=round(float(np.median(samples)), 2)
                if len(samples)
                else None,
            )
    outfile.write_text(
        json.dumps(dict(clips=metrics, matched_finger_minus_hold=pairs), indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("clips", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    main(args.clips, args.output)
