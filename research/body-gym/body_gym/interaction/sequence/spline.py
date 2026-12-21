"""Constrained 50 Hz interpolation. Change travel samples only and rehearse the complete path."""

from functools import lru_cache

import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded

from loopy.motion.body import Pose
from loopy.motion.generated import rehearsal_check, validate_path
from loopy.motion.reach import WriterCheck

from ..runtime import RATE, jerk, knots, rehearse
from ..shape import SCALE


@lru_cache(maxsize=384)
def system(n, mask, span):
    # D3 is the third difference with three actual history positions to the left
    # and a stationary continuation to the right. Solve on the unpinned samples.
    d = np.diff(np.eye(n + 6), n=3, axis=0)
    fixed = np.frombuffer(mask, dtype=bool)
    free = np.where(~fixed)[0]
    j = d[:, 3 + free]
    h = j.T @ j
    h.flat[:: len(free) + 1] += span**-6
    ab = np.zeros((4, len(free)))
    for k in range(min(4, len(free))):
        ab[k, : len(free) - k] = h.diagonal(-k)
    return free, j.T, cholesky_banded(ab, lower=True, check_finite=False)


def pins(x, packet):
    """Mask every sample that must remain exactly where the planner put it."""
    t = knots(packet)
    if t[-1] != len(x) - 1 or np.any(np.diff(t) < 0):
        raise ValueError("Bad timing")
    hard = np.ones_like(x, dtype=bool)
    for a, b in zip(t[::2], t[1::2], strict=False):
        hard[a + 1 : b] = np.abs(x[b] - x[a]) < 1e-10
    return hard


def solve(x, packet, span, previous=None, *, objective=None):
    """Minimize jerk plus a penalty on departure from the original gesture.

    The variable is a delta in physical coordinates. An entire stationary axis,
    an unowned interval, a scheduled arrival or a hold always has zero delta.
    """
    x = np.asarray(x, dtype=float)
    if span <= 0:
        raise ValueError("Bad timing or span")
    if previous is None:
        previous = np.repeat(x[:1], 3, axis=0)
    if np.shape(previous) != (3, 9) or not np.isfinite(previous).all():
        raise ValueError("Bad writer history")
    hard = pins(x, packet)
    if objective is None:
        objective = np.vstack((previous, x, np.repeat(x[-1:], 3, axis=0)))
    if objective.shape != (len(x) + 6, 9) or not np.isfinite(objective).all():
        raise ValueError("Bad objective")
    d3 = np.diff(objective, n=3, axis=0)
    change = np.zeros_like(x)
    groups = {}
    for axis, mask in enumerate(hard.T):
        if not mask.all():
            groups.setdefault(mask.tobytes(), []).append(axis)
    for mask, axes in groups.items():
        free, d, factor = system(len(x), mask, float(span))
        change[np.ix_(free, axes)] = cho_solve_banded(
            (factor, True), -d @ d3[:, axes], check_finite=False
        )
    return change


def allowed_fraction(x, delta, cap=0.12):
    # Directly enforce amplitude, axis deviation and speed by moving only partway
    # to the optimum. Preserve a single blend across axes for coordinated motion.
    size = np.linalg.norm((x - x[0]) / SCALE)
    if size < 1e-6:
        return 0.0
    norm = np.linalg.norm(delta / SCALE)
    alpha = min(1.0, 0.085 * size / max(1e-9, norm))
    limit = cap * np.maximum(np.ptp(x, axis=0), 0.025 * SCALE)
    alpha = min(alpha, float(np.min(limit / np.maximum(abs(delta), 1e-12))))
    v = np.diff(x, axis=0)
    dv = np.diff(delta, axis=0)
    slack = RATE / 50 - np.sign(dv) * v
    allowed = np.divide(
        slack, abs(dv), out=np.full_like(dv, np.inf), where=abs(dv) > 1e-10
    )
    return max(0.0, min(alpha, float(np.min(allowed))))


def smooth(x, packet, span, previous=None):
    delta = solve(x, packet, span, previous)
    return x + allowed_fraction(x, delta) * delta


def change_cost(x, previous=None):
    if previous is None:
        return jerk(x)
    joined = np.vstack((previous, x, np.repeat(x[-1:], 3, axis=0)))
    d = np.diff(joined, n=3, axis=0) * 50**3 / RATE
    return float(np.sqrt(np.mean(d * d)))


def checked(x, packet, commanded, check, span, previous=None):
    y = smooth(x, packet, span, previous)
    base = change_cost(x, previous)
    if base <= 1e-6 or change_cost(y, previous) >= base * 0.999:
        return x, "unchanged"
    try:
        validate_path(
            tuple(Pose(*row) for row in y), commanded, rehearsal_check(check), {}
        )
    except ValueError as e:
        return x, "fallback-" + str(e)
    return y, "smooth"


def propose(action, measured, commanded, span, *, check=None, previous=None):
    if check is None:
        check = WriterCheck("refined")
    x, packet = rehearse(action, measured, commanded, check)
    y, source = checked(x, packet, commanded, check, span, previous)
    return y, packet, source
