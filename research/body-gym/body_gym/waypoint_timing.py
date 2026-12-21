"""Retime a proposed body action on the 25 Hz waypoint clock."""

from copy import deepcopy
from dataclasses import astuple

import numpy as np

from loopy.motion.expression import SLEW
from loopy.motion.pose_goals import ConversationalGoals

from .conversation_contract import FACTOR, FIELD


def rehearses(action, state, *, commanded_state=None, check_samples=None):
    """Try the proposed path at the observed pose. The app rechecks its live command history."""
    from loopy.motion.body import Pose
    from loopy.motion.body_policy import decode_plan
    from loopy.motion.generated import validate_path
    from loopy.motion.reach import WriterCheck

    if not action["count"]:
        return False
    measured = Pose(*state)
    origin = measured if commanded_state is None else Pose(*commanded_state)
    try:
        samples, _ = decode_plan(action, measured, origin, ConversationalGoals,
                                 writer_origin=commanded_state is not None)
        if check_samples is not None and not check_samples(samples):
            return False
        validate_path(samples, origin, WriterCheck(), {})
    except ValueError:
        return False
    return True


def retime(action, measured, duration_scale):
    slower = deepcopy(action)
    travel = slower["seconds"][: slower["count"], 0]
    previous = np.asarray(astuple(measured))[FIELD]
    limits = np.array(list(ConversationalGoals.limits.values()))
    speed = np.array([SLEW[field] for field, _, _ in ConversationalGoals.axes.values()])
    for i in range(len(travel)):
        target = np.where(
            slower["axes"][i], slower["target"][i] * limits / FACTOR, previous
        )
        minimum = np.max(abs(target - previous) / speed) * np.pi / 2
        travel[i] = np.ceil(max(minimum + 0.04, travel[i] * duration_scale) * 25) / 25
        previous = target
    if slower["seconds"].sum() <= 2:
        return slower
    return None


def fit_packet_time(action, measured):
    """Shorten travel proportionally to fit one packet, retaining holds and slew limits."""
    original = retime(action, measured, 1.)
    if original is not None:
        return original
    shortest = retime(action, measured, 0.)
    if shortest is None:
        return None
    times = action["seconds"][:action["count"]]
    requested = int(np.rint(times[:, 0].sum() * 25))
    available = 50 - int(np.rint(times[:, 1].sum() * 25))
    for ticks in range(min(available, requested - 1), 0, -1):
        candidate = retime(action, measured, ticks / requested)
        if candidate is not None:
            return candidate
    return shortest
