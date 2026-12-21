"""Prepare antenna travel that the conversation writer can stop in one 20 ms tick.

The archived writer changes antenna velocity by up to 48 deg/s at 50 Hz.
Reserve a margin below that in the curvature and speed of voluntary accents.
These constraints are additional to the existing path and clearance checks.
"""

from dataclasses import astuple

import numpy as np

from loopy.motion.body import Pose
from loopy.motion.generated import rehearsal_check, validate_path

from ..runtime import knots
from .spline import smooth

SPEED = 0.88
EARS = (4, 5)


def capacity(n):
    if n < 2:
        raise ValueError("Need two samples for travel")
    return SPEED * (n - min(4, n // 2))


def constrained(points, times, pose, owned):
    """Project only owned antenna waypoints, before retiming and arbitration."""
    targets = np.asarray(points, dtype=float).copy()
    initial = np.array(astuple(pose))
    for i, t in enumerate(times):
        remaining = capacity(round(50 * t))
        for j in EARS:
            if j in owned:
                targets[i, j] = initial[j] + np.clip(
                    targets[i, j] - initial[j], -remaining, remaining
                )
        initial = targets[i]
    return targets


def taper(n, change):
    """Cosine velocity ramps with a flat middle when the movement requires it."""
    if abs(change) > capacity(n) + 1.0e-6:
        raise ValueError("Antenna travel exceeds the step budget")
    k = min(n // 2, int(np.floor(n - abs(change) / SPEED + 1.0e-6)))
    if k < 1:
        raise ValueError("Missing ramp time")
    velocity = np.ones(n)
    velocity[:k] = 0.5 - 0.5 * np.cos(np.pi * (np.arange(k) + 0.5) / k)
    velocity[-k:] = velocity[:k][::-1]
    return change * velocity.cumsum() / velocity.sum()


def reference(x, packet, span=4, previous=None):
    """Retain every scheduled arrival and hold. Replace only the fast ramps."""
    y = smooth(x, packet, span, previous)
    times = knots(packet)
    for a, b in zip(times[::2], times[1::2], strict=False):
        if b == a:
            continue
        for axis in EARS:
            if np.max(abs(np.diff(y[a : b + 1, axis]))) <= SPEED and (
                abs(y[a + 1, axis] - x[a, axis]) < 0.4
                and abs(y[b - 1, axis] - x[b, axis]) < 0.4
                and np.max(abs(np.diff(y[a : b + 1, axis], n=2)), initial=0) < SPEED
            ):
                continue
            curve = taper(b - a, x[b, axis] - x[a, axis])
            y[a + 1 : b, axis] = x[a, axis] + curve[:-1]
    if not np.array_equal(x[times], y[times]):
        raise ValueError("Inexact waypoint")
    v = np.diff(y[:, EARS], axis=0)
    if (
        np.max(abs(v), initial=0) > SPEED + 1.0e-6
        or np.max(abs(np.diff(v, axis=0)), initial=0) > 0.95
    ):
        raise ValueError("Antenna motion cannot stop within one tick")
    return y


def checked(x, packet, pose, reach, span, previous):
    y = reference(x, packet, span, previous)
    validate_path(tuple(Pose(*row) for row in y), pose, rehearsal_check(reach), {})
    return y, "brake"
