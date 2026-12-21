"""Causal detector history and the optional learned gaze proposal. Angles are degrees."""

from collections import deque

import numpy as np

from loopy.perception.attention import Attention, Face


class PursuitHistory:
    frames = 4
    width = 8

    def __init__(self):
        self.history = deque(maxlen=self.frames)
        self.sequence = None
        self.last_stamp = float("-inf")

    def observe(self, obs, now, origin, velocity, body_yaw, allowed):
        if obs.sequence != self.sequence:
            self.sequence = obs.sequence
            if (
                obs.received_at <= self.last_stamp
                or obs.received_at - self.last_stamp > 0.65
            ):
                self.history.clear()
            self.last_stamp = obs.received_at
            c = max(
                obs.candidates,
                key=lambda c: c.width * c.height * c.confidence,
                default=None,
            )
            frame = [0.0] * self.width
            if c is not None:
                frame = [
                    1.0,
                    c.yaw / 40.0,
                    c.pitch / 25.0,
                    c.x + c.width / 2 - 0.5,
                    c.y + c.height / 2 - 0.5,
                    c.width,
                    c.confidence,
                    min(len(obs.candidates), 3) / 3.0,
                ]
            self.history.append((obs.received_at, frame))
        features = []
        for stamp, frame in reversed(self.history):
            features.extend(frame if 0 <= now - stamp <= 1.1 else [0.0] * self.width)
        features.extend([0.0] * (self.frames * self.width - len(features)))
        features.extend(
            [
                origin[0] / 40.0,
                origin[1] / 25.0,
                velocity[0] / 30.0,
                velocity[1] / 30.0,
                body_yaw / 45.0,
                float(allowed),
                min(max(now - obs.received_at, 0.0), 1.0),
            ]
        )
        return np.array(features, dtype=np.float32)


class FacePursuit:
    @classmethod
    def from_checkpoint(cls, checkpoint):
        path = checkpoint / "face-pursuit.npz"
        return cls(path) if path.is_file() else None

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.weights = [data[name] for name in ("w1", "b1", "w2", "b2", "w3", "b3")]
            self.mask = data["mask"]
            self.threshold = float(data["threshold"])
        w1, b1, w2, b2, w3, b3 = self.weights
        width = b1.size
        expected = [
            (width, 39),
            (width,),
            (width, width),
            (width,),
            (3, width),
            (3,),
            (39,),
        ]
        arrays = (w1, b1, w2, b2, w3, b3, self.mask)
        if (
            not width
            or any(
                a.shape != shape or not np.isfinite(a).all()
                for a, shape in zip(arrays, expected, strict=True)
            )
            or not np.isfinite(self.threshold)
        ):
            raise ValueError("Invalid face pursuit weights")
        self.history = PursuitHistory()
        self.sampled_at = float("-inf")
        self.face = None
        self.ambiguous_until = float("-inf")

    def prefer_association(self, obs, now):
        if len(obs.candidates) > 1 and 0 <= now - obs.received_at <= Attention.FRESH_S:
            self.ambiguous_until = max(self.ambiguous_until, obs.received_at + 0.75)
        return now <= self.ambiguous_until

    def proposal(self, features):
        w1, b1, w2, b2, w3, b3 = self.weights
        hidden = np.tanh((features * self.mask) @ w1.T + b1)
        return np.tanh(hidden @ w2.T + b2) @ w3.T + b3

    def step(self, obs, now, origin, velocity, body_yaw, allowed):
        fresh = 0 <= now - obs.received_at <= Attention.FRESH_S
        if not allowed or not fresh or not obs.candidates:
            self.face = None
        if fresh and (
            obs.received_at - self.sampled_at >= 0.235
            or obs.received_at < self.sampled_at
        ):
            self.sampled_at = obs.received_at
            x = self.history.observe(obs, now, origin, velocity, body_yaw, allowed)
            if allowed and obs.candidates:
                gate, yaw, pitch = self.proposal(x)
                self.face = (
                    Face(
                        origin[0] + float(yaw) * 30.0,
                        origin[1] + float(pitch) * 20.0,
                        obs.received_at,
                    )
                    if gate >= self.threshold
                    else None
                )
        return self.face
