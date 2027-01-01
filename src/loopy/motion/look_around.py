"""Looking around on purpose: head and torso turn from one end of what Loopy can see to the other, and rest at each view for one sharp picture.

``stops`` says where to look and ``Sweep`` takes the body there. A ``StreamBody`` plays a sweep as it plays a performance, so every stop,
hold, lease and newer request ends it on the next tick. ``Turn`` sees to it that ten degrees to the left are ten, and ``Stay`` keeps her
looking there for a while, alive.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from loopy.contracts.performance import Cue
from loopy.motion.assist import BODY_EDGE_DEG, BODY_MAX, GAZE_YAW_MAX
from loopy.motion.expression import ant
from loopy.motion.view import ease

PARTS, ALSO, PACES = ("all", "left", "right"), ("up", "down", "both"), ("slow", "normal", "quick")
ROWS = dict(level=-2., up=-14., down=9.)  # pitch
HIGH, LOW = -14., 11.  # any higher the head cannot turn far aside, and any lower not at all
APART = dict(slow=33., normal=36., quick=48.)  # degrees between two views at most. A picture shows 73
LINGER_S = dict(slow=(.9, 1.9), normal=(0., .6), quick=(0., .1))  # stay so long once the picture is there, never twice the same
EDGE = 3.5  # stay this far from where the neck would touch the shell
NEAR_DEG, SLOW_DPS = 4., 5.  # a head this near to its view, and no faster, has arrived
ARRIVE_S = 3.5  # and one that has not by then stops where it is
BLIND = "the camera has stopped"  # after two views in a row without a picture
LEAN = ((2., 5.), (20., 30.), (10., 20.))  # degrees: the head's tilt, for which there is little room far aside, how far out the ears are, and how much farther the one on the side it looks to


ASIDE_PITCH = -6.  # at this height the neck turns farthest with the head upright


def reach(stream, pitch):
    """How far aside the gaze gets at this height, with the torso turned as well."""
    return min(GAZE_YAW_MAX, BODY_MAX - BODY_EDGE_DEG + min(stream.reaches(pitch))) - EDGE


def within(stream, yaw, pitch):
    """The view nearest to this one that the head can turn to."""
    pitch = max(HIGH, min(LOW, pitch))
    far = reach(stream, pitch)
    return max(-far, min(far, yaw)), pitch


def stops(reach, *, part="all", also=None, pace="normal", start=0.):
    """[(yaw, pitch)] from one end to the other, beginning at the end nearer to ``start``. A second row comes back the other way.

    ``reach`` is a function of the pitch.
    """
    rows = ["level", *(("down", "up") if also == "both" else (also,) if also else ())]
    out, side = [], 1. if start > 0 else -1.
    for row in rows:
        pitch = ROWS[row]
        far = reach(pitch)
        yaws = np.linspace(-far, far, math.ceil(2 * far / APART[pace]) + 1)
        yaws = [y for y in yaws.tolist() if part == "all" or y * (1 if part == "left" else -1) > 1.]
        if part != "all":
            side = -1. if part == "left" else 1.  # outwards from the middle
        yaws.sort(reverse=side > 0)
        if out and part != "all" and abs(out[-1][0] - yaws[0]) > abs(out[-1][0] - yaws[-1]):
            yaws.reverse()
        out += [(y, pitch) for y in yaws]
        side = -side
    return out


class Turn:
    """A turn by so many degrees, as measured. The neck has play and hangs, so a head stops a degree or two beside its command."""

    SETTLE_S, NEAR_DEG, MOST_DEG, TRIES, S = .3, .7, 4., 3, .3

    def __init__(self, field, start, degrees):
        self.field, self.start, self.degrees, self.tries = field, start, degrees, 0
        self.moved = 0.

    def correct(self, pose, measured):
        """The way from ``pose`` to where the measured head should come to rest, or None when it is there or cannot get any nearer."""
        self.moved = getattr(measured, self.field) - self.start
        short = self.degrees - self.moved
        if abs(short) <= self.NEAR_DEG or self.tries >= self.TRIES:
            return None
        self.tries += 1
        there = getattr(pose, self.field) + max(-self.MOST_DEG, min(self.MOST_DEG, short))
        ticks = round(self.S * 50)
        return tuple(replace(pose, **{self.field: getattr(pose, self.field) + (there - getattr(pose, self.field)) * ease(i / ticks)})
                     for i in range(ticks + 1))


def arrived(motion, yaw, pitch):
    """Whether the command has all but come to rest at this view, or as near to it as the neck lets it."""
    pose, vel = motion.pose, motion.vel
    return (max(abs(vel.yaw), abs(vel.pitch), abs(vel.body)) < SLOW_DPS
            and abs(pose.yaw - yaw) < NEAR_DEG and abs(pose.pitch - pitch) < 2 * NEAR_DEG)


@dataclass(frozen=True, slots=True)
class Stop:
    """One view, with the fields of a performance's ``Step`` that a body asks for."""

    yaw: float
    pitch: float
    lean: tuple = (0., 0., 0.)
    speed: str = "fast"
    skill = "look"
    target = "view"
    name = ""
    size = "normal"
    count = reps = 1
    hold_s = 0.
    when = "after"
    word = who = until = ""
    for_s = None
    cued = False
    summary = "look around"

    def carry(self, act):
        """The act that takes the body there: no gesture, but the head tilts a little and an ear goes ahead to the side it looks to."""
        roll, up, apart = self.lean
        roll = min(roll, 3.) if abs(self.yaw) > 45 else roll
        side = -1. if self.yaw < 0 else 1.
        posture = np.array([-side * roll, 0., 0., 0., *ant(up, -side * apart), .003, 0., .002])
        return replace(act, stage="rest", clip=None, posture=posture, mirror=False, until=math.inf, asked=None, blend=.45, then=None, idle=0.)


class Sweep:
    """Goes from view to view. ``take(since, done)`` gets a sharp picture from ``since`` on and calls ``done`` with it, or with None.
    ``there(yaw, pitch)`` says whether the head has arrived.

    It has what a body wants of a ``PerformanceRun``. ``ended`` is called once, with the sweep, however it ends.
    """

    def __init__(self, where, take, there, *, pace="normal", ended=None, seed=None):
        rng = random.Random(seed)
        self.plan = SimpleNamespace(steps=tuple(Stop(y, p, tuple(rng.uniform(*r) for r in LEAN), "normal" if pace == "slow" else "fast") for y, p in where),
                                    kept=frozenset(), keep=(), rules=None, style="curious", timeout_s=300., cancel_on=())
        self.lingers = [rng.uniform(*LINGER_S[pace]) for _ in where]
        self.take, self.there, self.ended = take, there, ended
        self.index, self.phase, self.since = 0, "move", None
        self.views, self.missed = [], []  # the pictures, and the stops that have none
        self.history, self.outcome, self.taken_at = [], None, None

    @property
    def cue(self):
        if self.outcome is None:
            return Cue(self.index, self.plan.steps[self.index], self.phase, self.since or 0., 1, math.inf)

    def advance(self, now, seen=()):
        """The Cue as it is now, or None once it is over."""
        if self.since is None:
            self.since = now
        if self.outcome is None and self.phase == "move":
            step = self.plan.steps[self.index]
            if self.there(step.yaw, step.pitch) or now - self.since > ARRIVE_S:
                self.phase, self.since, self.taken_at = "hold", now, None
                stop = self.index
                self.take(now, lambda view: self._got(stop, view))
        elif self.outcome is None and self.taken_at is not None:
            self.taken_at = self.taken_at or now
            if now - self.taken_at >= self.lingers[self.index]:
                self.index, self.phase, self.since, self.taken_at = self.index + 1, "move", now, None
                if self.index == len(self.plan.steps):
                    self.index -= 1
                    self._end("finished")
        return self.cue

    def _got(self, stop, view):
        if self.outcome is None and stop == self.index and self.phase == "hold" and self.taken_at is None:
            self.taken_at = 0.  # from the next tick on
            if view is not None:
                return self.views.append(view)
            blind = bool(self.missed) and self.missed[-1] is self.plan.steps[stop - 1]
            self.missed.append(self.plan.steps[stop])
            if blind:
                self._end(BLIND)

    def stop(self, now, reason="told to stop"):
        self._end(reason)

    def _end(self, reason):
        if self.outcome is None:
            self.outcome = reason
            if self.ended is not None:
                self.ended(self)


@dataclass(frozen=True, slots=True)
class Rest(Stop):
    """One place that she looks at as she stays: unlike at a stop, she breathes there and her ears go on."""

    speed: str = "slow"

    def carry(self, act):
        return replace(Stop.carry(self, act), idle=act.idle, blend=.7)


class Stay:
    """She has looked where somebody asked her to, and goes on looking there: her eyes go a little way about and come back, and she
    breathes. When nobody has said a word for a while it is over, and she turns back to whoever she is with.

    It has what a body wants of a ``PerformanceRun``. ``quiet(now)`` is for how long nobody has spoken, and by ``until`` it is over in any case.
    """

    QUIET_S = 8., 12.
    STILL_S = 1.6  # so long after she has arrived she only begins to move again: the picture of what is there is taken meanwhile
    LINGER_S, ABOUT_S = (1.8, 3.6), (1.2, 2.6)  # at the place itself, and beside it
    ABOUT = (3., 5.5), (1.5, 3.5)  # degrees aside, which is less than ``decide.SWAYS_DEG``, and up or down
    LEAN = (0., 2.), (12., 30.), (6., 16.)  # as ``look_around.LEAN``

    def __init__(self, yaw, pitch, near, quiet, *, until, request=None, seed=None):
        """``near(yaw, pitch)`` is the nearest place that the gaze gets to."""
        rng = random.Random(seed)
        self.quiet, self.until, self.request = quiet, until, dict(request or {})
        self.quiet_s, places, side = rng.uniform(*self.QUIET_S), [], rng.choice((-1., 1.))
        for i in range(10):  # more than there is time for
            aside, up = (rng.uniform(*r) for r in self.ABOUT)
            places.append(near(yaw + side * aside, pitch + rng.choice((-1., 1.)) * up) if i % 2 else near(yaw, pitch))
            side = -side if i % 2 and rng.random() < .7 else side
        self.lingers = [rng.uniform(*(self.ABOUT_S if i % 2 else self.LINGER_S)) for i in range(len(places))]
        self.plan = SimpleNamespace(steps=tuple(Rest(y, p, tuple(rng.uniform(*r) for r in self.LEAN)) for y, p in places),
                                    kept=frozenset(), keep=(), rules=None, style="curious", timeout_s=300., cancel_on=())
        self.index, self.began, self.since, self.history, self.outcome, self.why = 0, None, None, [], None, ""

    @property
    def cue(self):
        if self.outcome is None:
            return Cue(self.index, self.plan.steps[self.index], "move", self.since or 0., 1, math.inf)

    def advance(self, now, seen=()):
        """The Cue as it is now, or None once it is over."""
        if self.began is None:
            self.began = self.since = now
        if self.outcome is None and min(now - self.began, self.quiet(now)) > self.quiet_s:
            self.outcome, self.why = "finished", "you had looked there for a while and nobody said any more"
        elif self.outcome is None and now >= self.until:
            self.outcome, self.why = "finished", "you had looked there for as long as you do when somebody asks"
        elif self.outcome is None and now - self.since > self.lingers[self.index] and self.index + 1 < len(self.plan.steps):
            self.index, self.since = self.index + 1, now
        return self.cue

    def stop(self, now, reason="told to stop"):
        self.outcome = self.outcome or reason
