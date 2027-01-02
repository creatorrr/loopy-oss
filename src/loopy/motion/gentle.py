"""What a hat on her head allows: small moves, none of them fast, and of all dances a sway or the ears alone.

In a lively dance, at 28 degrees and 19.8 rad/s2, a hat of 20 g with its weight 23 mm above her crown was computed to pull sideways with
up to 0.12 N. Within these limits it is less than 0.1 N, and four thin strips of tape are reckoned to hold 0.39. They are for a first try.
The body plans within ``AXES`` and ``SIZE``. The writer has the last word on everything with ``calm``, whoever moves her.
"""

from __future__ import annotations

import math
from dataclasses import replace

from loopy.motion.expression import SLEW

TILT = 15.  # degrees from upright, forward and aside together
SPEED = 60.  # degrees a second for each axis of the head. Her eyes need up to 56 to follow somebody
SHIFT = .006  # metres up, down and aside
EARS = 45.  # degrees from upright. A cap with holes for the ears has a band beside each, and from about 65 on an ear lies on it
AXES = dict(roll=7., pitch=13., x=SHIFT, y=SHIFT, z=SHIFT, right=EARS, left=EARS)  # which leaves her tilt just under ``TILT``
LOOKS = 12.  # and the eyes look no farther up or down than this
SIZE = .5  # of a gesture as it was recorded
PACE = {**SLEW, **{axis: min(SLEW[axis], SPEED) for axis in ("roll", "pitch", "yaw")}}
SWAYS = frozenset({"groove", "headbang", "conducted", "copy_rhythm"})  # become a sway. ``antenna_dance`` leaves the head alone as it is


def calm(goals, pose):
    """Bring a tick's goals (by axis) within the limits. Whoever is beyond them already is not pulled back, but goes no farther."""
    tilt, most = math.hypot(goals["roll"], goals["pitch"]), max(TILT, math.hypot(pose.roll, pose.pitch))
    if tilt > most:
        goals["roll"], goals["pitch"] = goals["roll"] * most / tilt, goals["pitch"] * most / tilt
    for axis in ("x", "y", "z", "right", "left"):
        most = max(AXES[axis], abs(getattr(pose, axis)))
        goals[axis] = max(-most, min(most, goals[axis]))


def unhurried(request):
    """A named movement as she plans it with a hat on. The writer alone would cut it off at the limits, and that jerks more than no limit at all."""
    size = request.get("size", "normal")
    if request["movement"].startswith("tilt_"):  # an ordinary one is all of ``TILT``, and her chin is a little up already
        size, request = "small", dict(request, degrees=min(AXES["roll"], request["degrees"])) if request.get("degrees") else request
    return dict(request, speed="slow", size="normal" if size in ("large", "maximum") else size)


def soften(step):
    """A step of a performance or a reaction as she does it with a hat on."""
    return replace(step, skill="sway") if step.skill in SWAYS else step
