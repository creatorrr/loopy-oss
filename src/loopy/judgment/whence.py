"""Where in the room a sound is, from many answers of the microphone array and where the head was at each of them.

The four microphones sit in one line across the top of the head and turn with it. One answer is an angle to that line, and so it
means two places: one in front and the same one behind. But when the head has turned ten degrees to the left, a sound in front has
gone ten degrees to the right in the answers and one behind ten to the left, and only one place in the room fits them all. The
answers have faults of their own, and every one of them is in the model here: straight ahead for much that is to one side, two
angles that mean nothing, and now and then anything at all. Nothing here moves the head or waits for an answer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

ROOM = np.arange(-175., 181., 5.)  # all round, in degrees of the room, positive to the left
NEAR_DEG, FAR_DEG = 15., 30.  # what is this near is one place, and what is this far off another
HEIGHT = math.radians(10.)  # people sit and stand a little above it

# Measured on 25 December 2026 beside music from a phone in a hand and people whose faces were in view, and on 11 October at 45 degrees.
# None of them has to be exact: half or double of any changes little.
SIZE, SPREAD, WIDER = .9, 3.5, .15  # an angle comes out this much too small, so many degrees wrong, and more to the sides
AHEAD, AHEAD_DEG = .25, 2.  # so often it says "straight ahead"
ANYTHING = .1
# Degrees left that it says for no reason, wherever the head is turned, and their spread. The one to the right does not come every day, and on some
# days it is every fifth answer. Without it here a voice would be put beside whoever speaks. -57 is none, though it mirrors the second: a voice
# from far to the right does come out as that.
PHANTOMS = (27., 2.), (58., 3.5), (-25., 2.)
FAINT_DB, LOUD_DB, MANY, FEW = -36., -20., .55, .15  # below the first level so many answers are such, and above the second so few
ENOUGH = 1.5  # however often it says one of them, it is no better a reason than this many answers
AGAIN = .4  # ten times a second it says much the same thing again, and that counts for so much of a new answer
AWHILE_S = 15.  # after so long an answer counts for a third

IN_FRONT = 5.  # Loopy sits before whoever it is with, so a place in front is so much likelier than one behind
FACE_DEG, FACE, LIPS = 12., 4., 3.  # a voice is so much likelier to be where a face is, and again where lips move
EMPTY = .4  # and so much less likely in the middle of the picture with nobody there, who may be hidden, or a loudspeaker
STAYS = .8  # how likely a noise is to come from where the last one like it did, and a voice from where it was heard before


@dataclass
class Answer:
    """What the array said about one moment, and how the head was then."""

    at: float
    off: float  # degrees left of where the head looked
    yaw: float
    pitch: float = 0.
    roll: float = 0.
    counts: float = 1.  # and for how much that counts, see ``AGAIN``
    level: float | None = None  # how loud the room was, once the ears have told

    @property
    def heading(self):
        """Where that is in the room, if it is in front."""
        return self.yaw + self.off


@dataclass(frozen=True)
class Place:
    bearing: float
    sure: float  # the chance that it is there
    other: float  # the likeliest place that is not near it, mostly the same angle behind
    doubt: float  # and the chance of that one

    @property
    def sides(self):
        """Whether all that is open is in front or behind, which another answer with the head turned a little would tell."""
        return self.sure + self.doubt > .5 and self.doubt > self.sure / (IN_FRONT + 1) and (abs(self.bearing) > 90) != (abs(self.other) > 90)


def apart(a, b):
    """Degrees between two bearings, the short way round."""
    return abs((a - b + 180) % 360 - 180)


GAPS = apart(ROOM[:, None], ROOM)


def heard_at(room, yaw, pitch=0., roll=0.):
    """The angle to the line of microphones, as degrees left of ahead, for a sound at ``room``."""
    b, p, r = np.radians(room - yaw), np.radians(pitch), np.radians(roll)
    x = math.cos(HEIGHT) * (np.sin(p) * np.sin(r) * np.cos(b) + np.cos(r) * np.sin(b)) + math.sin(HEIGHT) * np.cos(p) * np.sin(r)
    return np.degrees(np.arcsin(np.clip(x, -1, 1)))


def _bell(x, wide):
    return np.exp(-.5 * (x / wide) ** 2) / (wide * 2.5066)


def fits(answers, now):
    """How well each place of ``ROOM`` explains the answers, as the logarithm of their chances."""
    off, yaw, pitch, roll = np.array([(a.off, a.yaw, a.pitch, a.roll) for a in answers]).T[:, :, None]
    want = SIZE * heard_at(ROOM, yaw, pitch, roll)
    loud = np.array([.5 if a.level is None else (a.level - FAINT_DB) / (LOUD_DB - FAINT_DB) for a in answers])[:, None]
    phantom = MANY + (FEW - MANY) * np.clip(loud, 0, 1)
    p = (1 - AHEAD - ANYTHING) * _bell(off - want, SPREAD + WIDER * abs(want)) + AHEAD * _bell(off, AHEAD_DEG) + ANYTHING / 180
    p = (1 - phantom) * p + phantom * np.mean([_bell(off - at, wide) for at, wide in PHANTOMS], 0)
    counts = np.array([a.counts * math.exp(min(0., a.at - now) / AWHILE_S) for a in answers])
    for at, wide in PHANTOMS:
        same = abs(off[:, 0] - at) < 2 * wide
        counts[same] *= min(1., ENOUGH / max(counts[same].sum(), 1e-9))
    return counts @ np.log(p)


def chances(answers, now, before=None, seen=1., stays=STAYS):
    """The chance of each place of ``ROOM``. ``before`` are those of the last sound like this one, and ``seen`` is ``by_eye``."""
    p = np.where(np.abs(ROOM) <= 90, IN_FRONT, 1.)
    p = p / p.sum() if before is None else (1 - stays) * p / p.sum() + stays * before
    p = np.log(p * seen)
    p = p + fits(answers, now) if answers else p
    p = np.exp(p - p.max())
    return p / p.sum()


def agree(answers, bearing):
    """How many of the answers say that it is there."""
    off, yaw, pitch, roll = np.array([(a.off, a.yaw, a.pitch, a.roll) for a in answers]).T
    want = SIZE * heard_at(bearing, yaw, pitch, roll)
    return int(np.sum(abs(off - want) < 2 * (SPREAD + WIDER * abs(want))))


def by_eye(facing, half, faces, looking=True):
    """How much likelier a voice is in each place for who is in view: ``faces`` are (bearing, whether their lips move)."""
    out = np.where(looking & (apart(ROOM, facing) < half), EMPTY, 1.)
    for bearing, lips in faces:
        out = np.where(apart(ROOM, bearing) <= FACE_DEG, np.maximum(out, FACE * (LIPS if lips else 1.)), out)
    return out


def place(p) -> Place:
    """The likeliest place, and the next one that is not the same."""
    near = (GAPS <= NEAR_DEG) @ p
    best = int(np.argmax(near + p))
    rest = np.where(GAPS[best] >= FAR_DEG, (GAPS <= NEAR_DEG) @ np.where(GAPS[best] > NEAR_DEG, p, 0.), 0.)
    other = int(np.argmax(rest))
    return Place(_middle(p, best), round(float(near[best]), 2), _middle(p, other), round(float(rest[other]), 2))


def _middle(p, k):
    here = p * (GAPS[k] <= NEAR_DEG)
    return round(float((ROOM[k] + ((ROOM - ROOM[k] + 180) % 360 - 180) @ here / here.sum() + 180) % 360 - 180), 1)
