"""Allow velocity through a sequence of antenna targets with a hard speed bound."""

from functools import lru_cache

import numpy as np
from scipy.linalg import cho_solve_banded

from loopy.motion.body import Pose
from loopy.motion.generated import rehearsal_check, validate_path

from .brake import EARS, SPEED, reference
from .spline import pins, solve, system
from .writer_curve import excursion_limits


@lru_cache(maxsize=160)
def basis(n, mask, radius):
    """Velocity sensitivity to a multiplier on each of the n-1 finite differences."""
    free, _, factor = system(n, mask, radius)
    diff = np.diff(np.eye(n), axis=0)[:, free]
    response = cho_solve_banded((factor, True), diff.T, check_finite=False)
    return free, response, diff @ response


def bounded(raw, fixed, radius, speed=SPEED):
    """Active-set projection in the jerk metric, with a conservative failure path.

    Each active equality fixes one signed speed. Solve the dual system, drop
    constraints with negative multipliers, and add the most violated bound.
    Ill-conditioned or infeasible cases use the existing tapered profile.
    """
    velocity = np.diff(raw)
    if np.max(abs(velocity), initial=0) <= speed + 1.0e-9:
        return raw
    free, response, gram = basis(len(raw), fixed.tobytes(), radius)
    current = velocity
    active = []
    signs = []
    for _ in range(len(raw) * 2):
        i = int(np.argmax(abs(current)))
        if i in active:
            raise ValueError("Dependent speed constraints")
        active.append(i)
        signs.append(np.sign(current[i]))
        while active:
            idx = np.array(active)
            direction = np.array(signs)
            rhs = velocity[idx] - direction * speed
            try:
                weights = np.linalg.solve(gram[np.ix_(idx, idx)], rhs)
            except np.linalg.LinAlgError as exc:
                raise ValueError("Infeasible speed profile") from exc
            inconsistent = direction * weights
            if inconsistent.min() > -1.0e-9:
                break
            remove = int(inconsistent.argmin())
            del active[remove]
            del signs[remove]
        if not active:
            raise ValueError("Empty speed profile")
        current = velocity - gram[:, idx] @ weights
        if np.max(abs(current)) <= speed + 1.0e-8:
            path = raw.copy()
            path[free] -= response[:, idx] @ weights
            if np.isfinite(path).all() and abs(np.diff(path)).max() <= speed + 1.0e-7:
                return path
            raise ValueError("Invalid projected velocity")
    raise ValueError("Speed solver exhausted its iteration budget")


def path(x, packet, previous, radius=5.0):
    fixed = pins(x, packet)
    offset = solve(x, packet, radius, previous)
    y = x + offset * excursion_limits(x, offset)
    for j in EARS:
        if fixed[:, j].all():
            continue
        z = bounded(x[:, j] + offset[:, j], fixed[:, j], radius)
        # Don't add large reversals to a small gesture.
        if max(
            np.max(z) - np.max(x[:, j]), np.min(x[:, j]) - np.min(z)
        ) > 0.08 * np.ptp(x[:, j]):
            raise ValueError("Antenna overshoot")
        y[:, j] = z
    if not np.array_equal(y[fixed], x[fixed]):
        raise ValueError("Pinned pose changed")
    v = np.diff(y[:, EARS], axis=0)
    if (
        np.max(abs(v), initial=0) > SPEED + 1.0e-6
        or np.max(abs(np.diff(v, axis=0)), initial=0) > 0.95
    ):
        raise ValueError("Antenna path cannot be stopped in a single frame")
    return y


def checked(x, packet, pose, reach, span, previous, *, radius=5.0):
    try:
        y = path(x, packet, previous, radius)
        validate_path(tuple(Pose(*r) for r in y), pose, rehearsal_check(reach), {})
        return y, "continuous"
    except ValueError as exc:
        # The original taper remains subject to the identical validation rule.
        z = reference(x, packet, span, previous)
        validate_path(tuple(Pose(*r) for r in z), pose, rehearsal_check(reach), {})
        return z, "taper-" + str(exc)
