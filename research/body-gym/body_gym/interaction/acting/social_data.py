"""Causal camera simulator. These weak targets specify a play convention.

The label is the scripted invitation and its stage, independent of tracker
outputs. The network sees only the perturbed measurements that have arrived.
"""

import math
import random
from dataclasses import dataclass

from loopy.perception.mirror_policy import Sample

KINDS = (
    "tilt",
    "lean",
    "tilt",
    "lean",
    "hold",
    "tilt",
    "lean",
    "both",
    "drop",
    "brief",
    "speak",
    "busy",
    "bob",
    "fidget",
    "wink",
    "still",
    "crop",
    "retreat",
    "tilt",
    "lean",
)


@dataclass(frozen=True)
class Exposure:
    at: float
    value: Sample | None
    labels: tuple[bool, bool]
    clipped: bool = False


@dataclass(frozen=True)
class Take:
    kind: str
    axis: int
    sign: int
    magnitude: float
    start: float
    end: float
    rate: float
    neutral: float
    frames: tuple
    duration: float
    busy: tuple
    invite: tuple
    listening: bool
    talking: bool

    def occupied(self, t):
        return self.busy[0] <= t < self.busy[1]


def schedule(split, n):
    """Jitter, camera frame loss and speeds shift between partitions."""
    if split not in ("train", "dev", "test", "stress", "confirmation", "audit"):
        raise ValueError(split)
    rng = random.Random(
        dict(
            train=701, dev=179, test=1097, stress=9851, confirmation=3497, audit=20959
        )[split]
    )
    for i in range(n):
        yield draw(rng, i, split)


def draw(rng, index, split):
    test = split in ("test", "stress", "confirmation", "audit")
    kind = KINDS[index % len(KINDS)]
    rate = (
        rng.choice((3.6, 4.0, 4.0, 4.0, 5.5, 7.0, 11.0))
        if test
        else rng.choice((4.0, 4.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0))
    )
    if split == "stress":
        rate = rng.choice((2.25, 3.0, 3.3, 13.0, 18.0))
    axis = {"tilt": 0, "lean": 1, "retreat": 1, "crop": 1, "both": 0, "wink": 0}.get(
        kind, index // len(KINDS) % 2
    )
    sign = -1 if kind == "retreat" or rng.random() < 0.5 else 1
    talking = kind == "speak" or (kind != "busy" and rng.random() < 0.12)
    listening = not talking and rng.random() < 0.5
    neutral = rng.uniform(-4.5, 4.5)
    start = rng.uniform(1.15, 1.7)
    travel = rng.uniform(0.14, 0.5) if test else rng.uniform(0.12, 0.43)
    hold = rng.uniform(0.64, 1.65)
    if kind == "hold":
        hold = 3.5
    end = start + travel + hold
    size = rng.uniform(0.56, 1.47)
    if kind in ("still", "fidget", "bob"):
        size = rng.uniform(0.02, 0.49)
    if kind in ("brief", "wink"):
        travel = rng.uniform(0.035, 0.11)
        end = start + travel + rng.uniform(0, 0.11)
    if kind == "speak":
        size = rng.uniform(0.64, 1.35)
    if kind == "drop":
        end = start + travel + 0.95
    duration = end + 1.95
    active = (start - 0.18, end + 0.15) if kind == "busy" else (-100.0, -99.0)
    # Disengage on small speech-related bobbing. An unmistakable invitation
    # still matters during an otherwise unoccupied speech beat.
    yes = kind not in ("fidget", "wink", "bob", "brief", "still", "crop", "busy") and (
        not talking or size >= 0.92
    )
    invite = (yes and axis == 0, yes and axis == 1)
    delay = rng.uniform(0.015, 0.095)
    wobble = rng.uniform(0.08, 0.18) if not test else rng.uniform(0.08, 0.27)
    arrival = 0.0
    t = 0.0
    frames = []
    angle_error = rng.uniform(0.45, 1.5)
    offset = rng.uniform(-0.012, 0.012)
    while t < duration:
        t += (1 + rng.uniform(-wobble, wobble)) / rate
        elapsed = t - start
        on = 0.0 <= elapsed and t <= end
        arrival = max(arrival + 0.001, t + max(0.0, delay + rng.uniform(-0.025, 0.026)))
        if rng.random() < (0.055 if test else 0.02) or (
            kind == "drop" and t > start + travel + 0.58 and t < end + 0.42
        ):
            frames.append(Exposure(arrival, None, (False, False)))
            continue
        p = max(0.0, min(1.0, elapsed / travel, 1 + (end - t) / travel))
        p = (0.5 - 0.5 * math.cos(math.pi * p)) if test else p * p * (3 - 2 * p)
        if kind == "drop" and t > end:
            p = 0.0
        v = sign * size * p
        roll = 20.0 * v if axis == 0 else 0.0
        distance = 0.25 * v if axis == 1 else 0.0
        if kind == "both":
            distance = 0.24 * v
        if kind == "bob":
            roll = 8 * math.sin(t * 9)
        if kind == "fidget":
            roll = 7 * math.sin(t * 5) + 1.8 * math.cos(t * 13)
            distance = 0.1 * math.cos(t * 6)
        clipped = kind == "crop" and p > 0.08
        confidence = rng.uniform(0.76, 1.0)
        missing = rng.random() < 0.04
        measured = roll + rng.gauss(0.0, angle_error)
        if kind == "wink" and on:
            measured += sign * rng.uniform(6, 18)
        if rng.random() < 0.018:
            measured += rng.choice((-18, 18))
        w = distance + offset + rng.gauss(0, 0.014)
        h = distance - offset + rng.gauss(0, 0.014)
        if test:
            w += 0.012 * math.cos(6 * t)
            h += 0.012 * math.cos(4 * t)
            measured += 0.65 * math.sin(5 * t)
        if kind == "crop":
            w += 0.33 * p
        value = Sample(
            t,
            None if missing else measured,
            None if clipped else w,
            None if clipped else h,
            confidence,
            listening,
            talking,
        )
        # Labels follow intended motion phase at exposure time, with no
        # observation of how long a future hold really lasts.
        ready = on and p >= 0.78 and elapsed >= 0.21
        label = (
            invite[0] and ready and not missing,
            invite[1] and ready and not clipped,
        )
        frames.append(Exposure(arrival, value, label, clipped))
    return Take(
        kind,
        axis,
        sign,
        size,
        start,
        end,
        rate,
        neutral,
        tuple(frames),
        duration,
        active,
        invite,
        listening,
        talking,
    )
