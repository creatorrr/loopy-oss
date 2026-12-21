"""Rank interpolants by their predicted effect on the pinned conversation writer."""

import numpy as np

from loopy.motion.body import Pose
from loopy.motion.generated import rehearsal_check, validate_path

from ..runtime import RATE
from ..shape import SCALE
from .spline import pins, solve

HEAD = (0, 1, 2, 3, 6, 7, 8)
EARS = (4, 5)


def excursion_limits(x, offset):
    """Retain the original 8.5% shape budget within each group of axes."""
    v = np.diff(x, axis=0)
    change = np.diff(offset, axis=0)
    slack = RATE / 50 - np.sign(change) * v
    limit = np.divide(
        slack,
        abs(change),
        out=np.full_like(change, np.inf),
        where=abs(change) > 1.0e-10,
    ).min(axis=0)
    cap = 0.12 * np.maximum(np.ptp(x, axis=0), 0.025 * SCALE)
    limit = np.minimum(limit, cap / np.maximum(np.max(abs(offset), axis=0), 1.0e-12))
    fraction = np.ones(x.shape[1])
    for group in (HEAD, (4,), (5,)):
        axes = list(group)
        size = np.linalg.norm((x[:, axes] - x[0, axes]) / SCALE[axes])
        displacement = np.linalg.norm(offset[:, axes] / SCALE[axes])
        budget = 0.085 * size / max(1.0e-10, displacement)
        fraction[axes] = max(0.0, min(1.0, budget, min(limit[axes])))
    return fraction


def projected(x, previous):
    """Simulate antenna response only. Final comparisons use the full writer."""
    from loopy.motion.motion import antenna_step

    y = np.concatenate([previous, x, np.repeat(x[-1:], 6, axis=0)])
    for j, name in zip(EARS, ("right", "left"), strict=True):
        if np.ptp(y[:, j]) < 1.0e-10:
            continue
        values = y[:, j].tolist()
        for i in range(4, len(y)):
            previous_value = values[i - 1]
            values[i] = antenna_step(
                previous_value,
                (previous_value - values[i - 2]) * 50,
                values[i],
                0.02,
                name,
            )
        y[:, j] = values
    return y


def cost(x, previous):
    y = projected(x, previous)
    return np.sum((np.diff(y, n=3, axis=0) / RATE) ** 2, axis=0)


def inverse(path):
    """Reference positions requesting these velocities in the braking law.

    A desired step d needs n = ceil(|d|/q) braking steps including this one.
    The corresponding distance is the sum of those steps, if the desired
    velocity is reachable. Always run the forward model to score the result.
    """
    q = 2400.0 / 50**2
    d = np.diff(path, axis=0)
    steps = np.maximum(1, np.ceil(abs(d) / q))
    target = path.copy()
    target[1:] = path[:-1] + steps * (d - np.sign(d) * q * (steps - 1) / 2)
    return target


def candidates(x, packet, previous, spans, command):
    for radius in spans:
        yield solve(x, packet, radius, previous)
    if not command:
        return
    hard = pins(x, packet)
    # The final three ticks of the simulated tail are used for ranking only.
    estimate = projected(x, previous)[:-3]
    predicted = estimate[3:-3]
    if np.max(np.abs(x[:, EARS] - predicted[:, EARS])) < 1.0e-8:
        return
    for radius in command:
        delta = solve(x, packet, radius, previous, objective=estimate)
        delta[:, HEAD] = 0
        yield delta
        target = inverse(predicted[:, EARS] + delta[:, EARS])
        adjusted = np.zeros_like(delta)
        adjusted[:, EARS] = target - x[:, EARS]
        adjusted[hard] = 0
        yield adjusted


def choose(x, packet, previous=None, spans=(2.0, 3.0, 4.0, 5.0, 7.0), *, command=()):
    if previous is None:
        previous = np.repeat(x[:1], 3, axis=0)
    best = x.copy()
    reference = cost(x, previous)
    lower = reference.copy()
    for offset in candidates(x, packet, previous, spans, command):
        scale = excursion_limits(x, offset)
        for weight in (1.0, 0.6):
            y = x + offset * scale * weight
            energy = cost(y, previous)
            for group in (HEAD, (4,), (5,)):
                axes = list(group)
                if energy[axes].sum() < lower[axes].sum() * 0.99999:
                    lower[axes] = energy[axes]
                    best[:, axes] = y[:, axes]
    return best if lower.sum() < reference.sum() * 0.999 else x


def checked(x, packet, pose, reach, previous=None, **options):
    y = choose(x, packet, previous, **options)
    if y is x:
        return x, "unchanged"
    try:
        validate_path(tuple(Pose(*row) for row in y), pose, rehearsal_check(reach), {})
    except ValueError as exc:
        return x, "fallback-" + str(exc)
    return y, "writer"
