"""Optional camera-rate classifier of opportunities for social motion.

Inputs are local geometry and activity flags. There is no image buffer. The
established trackers own calibration, direction, release, and travel limits.
"""

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

WINDOW = 0.85
CHANNEL = 11
WIDTH = CHANNEL * 2 + 5
LAYERS = ((32, WIDTH), (32,), (16, 32), (16,), (2, 16), (2,))


@dataclass(frozen=True, slots=True)
class Sample:
    stamp: float
    angle: float | None
    width: float | None  # log ratio to reference
    height: float | None
    confidence: float
    listening: bool = False
    talking: bool = False

    def movement(self):
        if self.width is None or self.height is None:
            return None
        # Apparent size change must have the same sign on both axes.
        x, y = self.width, self.height
        return min(x, y) if min(x, y) > 0 else max(x, y) if max(x, y) < 0 else 0.0


@dataclass(frozen=True, slots=True)
class Offer:
    tilt: bool = False
    lean: int = 0
    tilt_score: float = 0.0
    lean_score: float = 0.0


def _channel(stamp, history, scale):
    # Align samples with the most recent direction. A mirror image has exactly
    # the same probability of being answered, independent of mirror settings.
    if not history or history[0][0] != stamp:
        return [0.0] * CHANNEL
    sign = math.copysign(1.0, history[0][1])
    values = []
    for t, x in history:
        if x is None:
            break
        values.append((stamp - t, max(-2.0, min(2.0, sign * x / scale))))
    if not values:
        return [0.0] * CHANNEL
    first = [z for _, z in values[:4]] + [0.0] * (4 - min(4, len(values)))
    support = [(age, z) for age, z in values if age <= 0.48]
    mean = sum(z for _, z in support) / len(support)
    spread = max(z for _, z in support) - min(z for _, z in support)
    return [
        *first,
        values[1][0] if len(values) > 1 else 0.0,
        support[-1][0],
        min(6, len(support)) / 6,
        mean,
        spread,
        first[0] - first[1],
        min((z for _, z in support), default=0.0),
    ]


class History:
    def __init__(self):
        self.buffer = deque(maxlen=24)

    def clear(self):
        self.buffer.clear()

    def push(self, sample):
        t = sample.stamp
        if not math.isfinite(t) or self.buffer and t <= self.buffer[0].stamp:
            return None
        if self.buffer and t - self.buffer[0].stamp > 0.4:
            self.clear()
        self.buffer.appendleft(sample)
        while self.buffer and t - self.buffer[-1].stamp > WINDOW:
            self.buffer.pop()
        tilt = [(row.stamp, row.angle) for row in self.buffer if row.angle is not None]
        lean = [
            (row.stamp, row.movement())
            for row in self.buffer
            if row.width is not None and row.height is not None
        ]
        diff = (
            abs(sample.width - sample.height)
            if sample.width is not None and sample.height is not None
            else 0.0
        )
        return np.asarray(
            [
                *_channel(t, tilt, 20.0),
                *_channel(t, lean, 0.25),
                min(2.0, diff / 0.15),
                sample.confidence,
                float(sample.listening),
                float(sample.talking),
                float(sample.angle is not None),
            ],
            dtype=np.float32,
        )


class MirrorPolicy:
    """One readout per new exposure, with a pure NumPy inference path."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            version = data["version"].item()
            self.blend = None
            if version == 2:
                weights = data["blend"]
                if weights.shape != (2,) or not (0 <= weights[0] < weights[1] <= 1):
                    raise ValueError("Invalid tilt calibration")
                self.blend = tuple(map(float, weights))
            elif version != 1:
                raise ValueError("Unsupported mirror policy")
            self.w = [data[f"w{i}"].astype(np.float32) for i in range(len(LAYERS))]
            if any(
                x.shape != shape or not np.isfinite(x).all()
                for x, shape in zip(self.w, LAYERS, strict=True)
            ):
                raise ValueError("Invalid mirror weights")
            self.cut = data["cut"].astype(np.float32)
            if self.cut.shape != (2,) or not np.all((self.cut > 0) & (self.cut < 1)):
                raise ValueError("Invalid mirror thresholds")
        self.history = History()
        self.last = Offer()

    def reset(self):
        self.history.clear()
        self.last = Offer()

    def gain(self, score):
        if self.blend is None:
            return 0.0
        low, high = self.blend
        return min(1.0, max(0.0, (score - low) / (high - low)))

    def scores(self, x):
        a, b, c, d, e, f = self.w
        z = np.tanh(x @ a.T + b)
        z = np.tanh(z @ c.T + d)
        return 1.0 / (1.0 + np.exp(-np.clip(z @ e.T + f, -40.0, 40.0)))

    def observe(self, sample):
        if any(
            v is not None and not math.isfinite(v)
            for v in (
                sample.stamp,
                sample.angle,
                sample.width,
                sample.height,
                sample.confidence,
            )
        ):
            self.reset()
            return self.last
        x = self.history.push(sample)
        if x is None:
            return Offer()
        tilt, lean = map(float, self.scores(x))

        # Insist on independent visual evidence in agreeing directions. The
        # readout decides which of those changes deserve an answer.
        def supported(i):
            return x[i] > 0 and x[i + 1] > 0 and 0 < x[i + 4] <= 0.4

        sign = math.copysign(1.0, sample.movement() or 0.0)
        self.last = Offer(
            bool(tilt >= self.cut[0] and supported(0)),
            int(sign) if lean >= self.cut[1] and supported(CHANNEL) else 0,
            tilt,
            lean,
        )
        return self.last
