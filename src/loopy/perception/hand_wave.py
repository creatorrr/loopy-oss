"""Shoulder-relative hand history from four causally available camera samples."""

import asyncio
import logging
from collections import deque

import numpy as np

from loopy.perception.attention import FaceDetector


def features(history):
    points = np.asarray(history, float)
    if points.shape != (4, 7, 3):
        return None
    nose = points[:, 0, :2]
    shoulders = points[:, 1:3, :2]
    span = np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=-1)
    if (span < 0.022).any() or points[:, :3, 2].min() < 0.50:
        return None
    candidates = []
    for side in (0, 1):
        if points[:, [3 + side, 5 + side], 2].min() < 0.55:
            continue
        orientation = (-1, 1)[side]
        wrist = (points[:, 5 + side, :2] - nose) / span[:, None]
        elbow = (points[:, 3 + side, :2] - shoulders[:, side]) / span[:, None]
        wrist[:, 0] *= orientation
        elbow[:, 0] *= orientation
        # A raised but motionless hand is a control. Retain each reversal and
        # its travel, along with the height and lateral offset from the face.
        dx, dy = np.diff(wrist, axis=0).T
        flips = dx[:-1] * dx[1:] < 0
        reverse_travel = np.max(np.minimum(abs(dx[:-1]), abs(dx[1:])) * flips)
        candidates.append(
            np.r_[
                wrist[:, 1].mean(),
                wrist[:, 1].min(),
                wrist[:, 0].mean(),
                np.ptp(wrist[:, 0]),
                np.ptp(wrist[:, 1]),
                abs(dx).sum(),
                abs(dy).sum(),
                reverse_travel,
                np.ptp(elbow[:, 0]),
                elbow[:, 1].mean(),
                (wrist[:, 1] < 0.4).mean(),
                abs(wrist[:, 0]).mean(),
            ]
        )
    if not candidates:
        return None
    # Selecting the higher wrist keeps a one-handed greeting in view.
    best = min(candidates, key=lambda row: row[0])
    return np.asarray(best, np.float32)


class WaveReader:
    """One social cue per greeting, from independent pose-stamped exposures."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as ck:
            self.mean, self.scale = ck["mean"], ck["scale"]
            self.w0, self.b0 = ck["w0"], ck["b0"]
            self.w1, self.b1 = ck["w1"], ck["b1"]
            self.threshold = float(ck["threshold"])
        weights = (self.mean, self.scale, self.w0, self.b0, self.w1, self.b1)
        if (
            tuple(a.shape for a in weights)
            != ((12,), (12,), (24, 12), (24,), (1, 24), (1,))
            or not all(np.isfinite(a).all() for a in weights)
            or (self.scale <= 0).any()
            or not 0 < self.threshold < 1
        ):
            raise ValueError("invalid visual wave checkpoint")
        self.logit_threshold = np.log(self.threshold / (1 - self.threshold))
        self.detector = FaceDetector(pose_landmarks=True)
        self.lock = asyncio.Lock()
        self.retry_at = 0.0
        self.history = deque(maxlen=4)
        self.exposures = self.landmark_windows = self.positive_windows = self.greetings = 0
        self.previous_positive = self.latched = False
        self.stamp = self.last_positive = float("-inf")

    def sample(self, points, stamp, face=None):
        if stamp <= self.stamp:
            return False
        self.exposures += 1
        if stamp - self.stamp > 0.48:
            self.history.clear()
            self.previous_positive = False
        self.stamp = stamp
        points = np.asarray(points, float)
        if face is not None and points.shape == (7, 3):
            x, y, w, h = face
            if not (x <= points[0, 0] <= x + w and y <= points[0, 1] <= y + h):
                points = np.zeros((7, 3))
        self.history.append(points if points.shape == (7, 3) else np.zeros((7, 3)))
        f = features(self.history)
        positive = False
        if f is not None:
            self.landmark_windows += 1
            hidden = np.tanh(self.w0 @ ((f - self.mean) / self.scale) + self.b0)
            positive = (self.w1 @ hidden + self.b1).item() >= self.logit_threshold
        new = bool(positive and self.previous_positive and not self.latched)
        if positive:
            self.positive_windows += 1
            self.last_positive = stamp
            self.latched |= new
        elif stamp - self.last_positive >= 1.25:
            self.latched = False
        self.previous_positive = positive
        self.greetings += int(new)
        return new

    def status(self):
        return dict(exposures=self.exposures, landmark_windows=self.landmark_windows,
                    positive_windows=self.positive_windows, greetings=self.greetings)

    async def start(self):
        await self.detector.start()

    async def close(self):
        await self.detector.close()

    async def observe(self, observation):
        async with self.lock:
            return await self._observe(observation)

    async def _observe(self, observation):
        stamps = observation.get("exposure", ())
        if (
            not len(stamps)
            or observation.get("system2_directed")
            or observation.get("playback_turn")
            or observation.get("joy_onset")
        ):
            return None
        stamp = stamps[-1]
        if stamp >= 0 and stamp < self.stamp - 1.0:
            # An offline replay can reset the camera clock between episodes.
            self.history.clear()
            self.stamp = self.last_positive = float("-inf")
            self.latched = self.previous_positive = False
        if (
            stamp < 0
            or stamp <= self.stamp
            or not 0 <= observation["time"][0] - stamp <= 0.55
            or "room_onset_age" in observation
            or observation.get("mirroring_face_tilt")
        ):
            return None
        # Skip repeated exposures. One bounded full-frame landmark call keeps the
        # main Python writer independent of perception and its NumPy environment.
        clock = asyncio.get_running_loop().time
        if clock() < self.retry_at:
            return None
        try:
            await self.detector.start()
            points = await self.detector.detect(
                observation["rgb"][-1, :, :, ::-1], stamp
            )
        except (TimeoutError, RuntimeError, OSError, ValueError) as exc:
            self.history.clear()
            self.previous_positive = False
            self.retry_at = clock() + 5.0
            logging.getLogger(__name__).warning(
                "Hand landmark observation unavailable: %s", exc
            )
            return None
        if self.sample(points, stamp, observation.get("tracked_face_box")):
            return stamp
        return None
