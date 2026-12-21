"""Brisk performances of v62's own spoken reactions, in the existing writer.

The speech policy chooses the semantic gestures. A narrator can also change
posture inside a quotation or do a double take on an audible self-correction.
All these short beats use the head and antennas only.
"""

import re
from copy import copy
from dataclasses import asdict
from functools import lru_cache

from loopy.motion.pose_goals import ConversationalGoals


def cache_rehearsal_boxes(rehearsal):
    """Reuse identical geometric queries only inside this private rehearsal.

    The table is immutable. Both the live servo state and each path's simulated
    history stay independent. No approximation or rounding of the box keys.
    """
    table = getattr(rehearsal, "table", None)
    if table is not None:
        rehearsal.table = copy(table)
        rehearsal.table.box_gap = lru_cache(maxsize=512)(table.box_gap)
    return rehearsal


# Time to travel, then time to hold, in 25 Hz ticks. Head angles in degrees
# relative to the current gaze. Antenna angles are absolute degrees.
# A second, lighter dip lets a nod settle. A shake leads with opposite ears.
_BEATS = {
    "nod": (
        ((8, 0), (11, 1), (10, 0), (8, 0)),
        dict(pitch=(11, -7, 10.5, -3.5), roll=(2, -2.7, -2.9, -1.1)),
    ),
    "shake": (
        ((9, 0), (15, 0), (9, 0)),
        dict(
            yaw=(14, -13, 0),
            roll=(-5, 3, 0),
            pitch=(1, 3, 0),
            right=(-29, 3, -10),
            left=(4, 23, 10),
        ),
    ),
    "delivery-curiosity": (
        ((9, 0), (7, 5), (9, 2), (11, 0)),
        dict(
            roll=(10, 16, 12, 2),
            pitch=(-3, -6, 1, -1),
            right=(-34, -64, -19, -12),
            left=(4, 2, 41, 14),
        ),
    ),
    "delivery-pleased": (
        ((7, 0), (8, 1), (7, 0), (9, 0)),
        dict(
            roll=(-4, -10, -5, 0),
            pitch=(2, -6, -1, -2),
            right=(-14, -36, -17, -15),
            left=(18, 44, 25, 15),
        ),
    ),
    "delivery-disappointment": (
        ((8, 0), (10, 3), (11, 3)),
        dict(
            roll=(2, 6, 5), pitch=(5, 11, 8), right=(-24, -62, -80), left=(13, 25, 30)
        ),
    ),
}

# A distinct silhouette for a second voice. Open one antenna on the pickup,
# turn through the quoted line, and return the floor to the narrator.
_NARRATION = {
    "quotation": (
        ((10, 0), (10, 3), (9, 2), (13, 0)),
        dict(
            roll=(-9, -13, -7, 0),
            pitch=(-1, -4, -8, 0),
            right=(-4, -18, -52, -10),
            left=(38, 66, 50, 10),
        ),
    ),
    "double-take": (
        ((8, 1), (10, 0), (12, 3), (13, 0)),
        dict(
            roll=(-9, -1, 12, 2),
            pitch=(-7, -4, 6, 1),
            right=(18, -20, -76, -23),
            left=(46, 10, 1, 13),
        ),
    ),
}

QUOTED = ("quotation", "quotation-question", "quotation-elated", "quotation-doubt")
RESPONSES = (
    "bright",
    "wonder",
    "uncertain-aside",
    "answer-yes",
    "answer-no",
    "disappointed",
)
ACCENTS = (*QUOTED, "double-take", *RESPONSES)


def fit_acting_tilts(packet, pose, clear):
    """If already looking up, trade extra upward travel for a visible roll."""
    from loopy.motion.reach import tilt_apex

    axes = tuple(ConversationalGoals.axes)
    pitch, roll = axes.index("pitch_deg"), axes.index("roll_deg")
    limits = ConversationalGoals.limits
    targets = [row.copy() for row in packet["target"]]
    origin = asdict(pose)
    for mask, row in zip(packet["axes"], targets, strict=True):
        if not (mask[pitch] and mask[roll]):
            continue
        wanted = row[pitch] * limits["pitch_deg"]
        angle = row[roll] * limits["roll_deg"]
        if wanted < min(0., pose.pitch) and not clear(dict(origin, pitch=wanted, roll=angle)):
            angle, adjusted = tilt_apex(origin, angle, clear)
            row[pitch] = adjusted / limits["pitch_deg"]
            row[roll] = angle / limits["roll_deg"]
    return dict(packet, target=targets)


def directed_plan(name, pose):
    """Realize one selected speech accent relative to the current head pose."""
    if name in ("quotation", "double-take"):
        return narration_plan(name, pose)
    if name in ("answer-yes", "answer-no", "disappointed"):
        label = {
            "answer-yes": "nod",
            "answer-no": "shake",
            "disappointed": "delivery-disappointment",
        }[name]
        timing, axes = _BEATS[label]
        if label == "nod":
            axes = dict(axes, right=(-18, -33, -19, -27), left=(23, 38, 25, 32))
    elif name == "quotation-question":
        timing = ((9, 0), (12, 3), (8, 3), (10, 0))
        axes = dict(
            roll=(-7, -16, -14, -2),
            pitch=(-2, -7, -2, 0),
            yaw=(1, 3, 1, 0),
            right=(-15, -8, -55, -12),
            left=(46, 76, 50, 15),
        )
    elif name == "quotation-elated":
        timing = ((8, 0), (10, 2), (8, 2), (11, 0))
        axes = dict(
            roll=(-5, -13, -8, 0),
            pitch=(3, -6, 1, -1),
            right=(-28, -62, -27, -11),
            left=(35, 69, 50, 12),
        )
    elif name in ("quotation-doubt", "uncertain-aside"):
        timing = ((9, 0), (11, 2), (9, 1), (9, 0))
        axes = dict(
            roll=(7, -10, -6, 0),
            pitch=(1, 4, 2, 0),
            right=(-38, -10, -23, -11),
            left=(8, 49, 29, 11),
        )
    elif name == "bright":
        timing = ((8, 0), (11, 3), (9, 0), (10, 0))
        axes = dict(
            roll=(4, 13, 8, 0),
            pitch=(5, -7, 2, 0),
            right=(-28, -70, -41, -12),
            left=(31, 62, 24, 12),
        )
    elif name == "wonder":
        timing, axes = _BEATS["delivery-curiosity"]
    else:
        raise ValueError("Unknown acting gesture")
    return _packet(timing, axes, pose, fit=True)


_QUOTATION = re.compile(
    r'\b(?:said|asked|replied|whispered|shouted|exclaimed|wrote|added)\s*[,:]?\s*["“]([^"”]+)$',
    re.I,
)
_CORRECTION = re.compile(
    r"^\s*(?:oh[, ]+no|oh[, ]+dear|oops|whoops|uh[- ]oh|no[,]? wait)\b", re.I
)


def narration(observation):
    """Use only the current audible prefix. Never answer for a quoted speaker."""
    if (
        not observation.get("playback_turn")
        or observation.get("playback_phrase") is None
        or observation.get("playback_words_tail")
        or observation.get("playback_gesture_done")
    ):
        return None
    words = observation.get("playback_words", "")
    if observation.get("playback_prior_words", "").strip() and _CORRECTION.match(words):
        return "double-take"
    match = _QUOTATION.search(words.rstrip())
    if match and len(match[1].split()) >= 2:
        return "quotation"
    return None


def narration_plan(name, origin):
    return _packet(*_NARRATION[name], origin, fit=True)


def playful_plan(gesture, plan, origin, *, accompany=False):
    """Substitute a beat only for a compatible, already decoded speech packet."""
    if not isinstance(gesture, str) or gesture not in _BEATS:
        return None
    durations, angles = _BEATS[gesture]
    if plan["count"] != len(durations):
        return None
    if gesture == "nod" and accompany:
        # The checkpoint supplies a head-only nod. The local composer can
        # accompany it with the same two antenna beats used in the study.
        angles = dict(angles, right=(-18, -33, -19, -27), left=(23, 38, 25, 32))
    return _packet(
        durations,
        angles,
        origin,
        plan["axes"],
        accompany=accompany and gesture == "nod",
    )


def _packet(durations, angles, origin, owned=None, *, accompany=False, fit=False):
    goals = ConversationalGoals
    width = len(goals.axes)
    axes = [[0] * width for _ in range(4)]
    targets = [[0.0] * width for _ in range(4)]
    for j, (axis, (field, _, _)) in enumerate(goals.axes.items()):
        if field not in angles:
            continue
        base = 0.0 if field in ("right", "left") else getattr(origin, field)
        for i, angle in enumerate(angles[field]):
            value = (base + angle) / goals.limits[axis]
            if fit and field in ("roll", "pitch", "yaw"):
                value = min(1., max(-1., value))
            local = accompany and field in ("right", "left")
            if (owned is not None and not owned[i][j] and not local) or abs(value) > 1:
                return None
            axes[i][j] = 1
            targets[i][j] = value
    seconds = [[travel / 25, hold / 25] for travel, hold in durations]
    seconds.extend([[0.0, 0.0] for _ in range(4 - len(seconds))])
    return dict(count=len(durations), axes=axes, target=targets, seconds=seconds)
