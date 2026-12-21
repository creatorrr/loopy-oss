"""Run the frozen v57 hand reader in the isolated MediaPipe process."""

import hashlib
import json
import struct
import sys
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

# -I isolates the detector's NumPy/MediaPipe from the SDK. The companion
# model environment supplies the version of scikit-learn used in training.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(sys.argv[2])
import joblib
import wave_hands
from train_wave_hands import series_for_hand, summarize
from wave_crops import hand_inputs

SHA = "9b5be26d1ebd104cf150877514ced76fe277008e53d550abccaf237245065063"


class Scorer:
    def __init__(self, model, threshold):
        self.model, self.threshold = model, threshold
        self.reset()

    def reset(self):
        self.body, self.joints = deque(maxlen=12), deque(maxlen=12)
        self.previous = np.full(2, -24.0)
        self.armed, self.quiet = True, 0

    def score(self, joints, body):
        self.joints.append(joints)
        self.body.append(body)
        current = np.full(2, -24.0)
        if len(self.body) >= 4:
            for side in (0, 1):
                h, b = series_for_hand(
                    np.asarray(self.joints)[:, side],
                    np.asarray(self.body)[:, side],
                    side,
                )
                hr, br = summarize(h), summarize(b)
                if hr[-1] or br[-1]:
                    current[side] = self.model.predict_proba([np.r_[hr, br]])[0, 1]
        score = float(np.minimum(current, self.previous).max())
        self.previous = current
        event = self.armed and score >= self.threshold
        if score >= self.threshold:
            self.armed, self.quiet = False, 0
        else:
            self.quiet += 1
            self.armed |= self.quiet >= 4
        return score, bool(event)


def main():
    file = Path(sys.argv[1])
    if hashlib.sha256(file.read_bytes()).hexdigest() != SHA:
        raise ValueError("unexpected v57 checkpoint digest")
    ckpt = joblib.load(file)
    model = ckpt["model"]
    model.n_jobs = 1
    scorer = Scorer(model, ckpt["threshold"])
    if len(sys.argv) > 3:
        root = Path(sys.argv[3])
        from train_wave_hands import scores, windows

        for take in ("desk1", "desk2"):
            joints = np.load(root / "hands" / (take + ".npz"))["joints"]
            body = np.load(root / "features" / (take + ".npz"))["body"]
            scorer.reset()
            stream = [scorer.score(j, b) for j, b in zip(joints, body, strict=True)]
            expected = scores(model, windows(root, {"cache": take + ".npz"}))
            assert np.allclose([s for s, _ in stream], expected)
            print(take, [i for i, (_, e) in enumerate(stream) if e])
        return
    cv2.setNumThreads(1)
    with (
        mp.solutions.pose.Pose(
            static_image_mode=True, model_complexity=1, min_detection_confidence=0.4
        ) as pose,
        mp.solutions.hands.Hands(
            static_image_mode=True,
            model_complexity=1,
            max_num_hands=2,
            min_detection_confidence=0.4,
        ) as hands,
    ):
        wave_hands._detector = hands
        print("READY", flush=True)
        previous = [(-10, None), (-10, None)]
        last_generation, last_tick = -1, -1
        while header := sys.stdin.buffer.read(12):
            generation, tick, size = struct.unpack("<III", header)
            if size > 640 * 360 * 3:
                raise ValueError("oversized frame")
            frame = cv2.imdecode(
                np.frombuffer(sys.stdin.buffer.read(size), np.uint8), cv2.IMREAD_COLOR
            )
            if frame is None:
                raise ValueError("invalid frame")
            if generation != last_generation or tick - last_tick >= 12:
                scorer.reset()
                previous = [(-10, None), (-10, None)]
            else:
                for _ in range(last_tick + 1, tick):
                    scorer.score(np.full((2, 21, 3), np.nan), np.zeros((2, 7)))
            last_generation, last_tick = generation, tick
            thumb = cv2.resize(frame, (320, 240))
            marks = pose.process(cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)).pose_landmarks
            pts = (
                np.asarray(
                    [(p.x, p.y, p.visibility) for p in marks.landmark], np.float32
                )
                if marks
                else None
            )
            _, desc = hand_inputs(thumb, pts)
            subset = pts[[0, 11, 12, 13, 14, 15, 16]] if marks else np.zeros((7, 3))
            joints = wave_hands.tracked(frame, subset, previous, tick)
            score, event = scorer.score(joints, desc)
            print(
                json.dumps([score, event, bool(np.isfinite(joints).any())]), flush=True
            )


if __name__ == "__main__":
    main()
