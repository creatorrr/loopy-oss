"""No creeping: a slow way is rested out and then gone in one go, because a head that creeps trembles.

Every motor under the head rubs. It stands until its error is one or two degrees, lets go with a small jump and stands again, and the
head on top swings at each of them. The daemon and the motors' finest step of .088 degrees have little to do with it (18 ladders,
December 2026: research/measurements/creeping-2026-12-29.md). A way that takes four seconds trembles for most of them, and the same
way in about one second for half of that one. Quicker than that is no better, and neither are many small goes.

``Glide`` stands between the plan of ``MotionStream`` and the writer. While the plan creeps she rests, a degree or two behind at a leg
at most, and goes to where the plan will be when that is worth it or when the plan arrives. Whatever is quick passes through as it is:
what she owes when it begins is made good underneath it.

Half of what the gyroscope still found lay in a first go at the beginning of a long slow way, because her breath had her on the way
already or a mood drew her head back a little too fast for creeping. With ``once`` such a way is one single go at its end. And going down
trembles two to three times more than going up: the weight drives the legs, and the motors only let go. With ``falls`` she goes down the
way things fall, with a slow start and a quick end. Both come from a model of the legs and older runs, and have not been on a robot yet
(tools/robot/ladder.py --downs --against ways:one tries them there).
"""

from __future__ import annotations

import math

import numpy as np

DT = .02
HOW = "off", "ways", "all", "one", "fall"  # what ``--glide`` offers. "one" is "ways" with ``once``, and "fall" that with ``falls``
SHELL = np.array([0, 1, 2, 3, 6, 7, 8])  # not the ears, which have their own way of not creeping
CREEPS = 8.  # degrees a second: with every leg slower than this the head trembles
OWED = 2.  # degrees that a leg, the head or the torso may be behind the plan while she rests
MOST = 14.  # and on a long way that is to be gone at its end
GO_S, JOIN_S = .8, .5  # one go, and to make good what is owed when something quick begins
LEAST_S = .6  # a shorter slow stretch is the end or the beginning of something else
STILL, SETS_OUT = .15, 1.  # degrees a second: slower than this she stands, and faster she is on her way already
NEAR, APART = .1, .5  # degrees: so near is there, and with less than this besides her breath she only breathes
# With ``once``, on a long slow way: she sets off by herself above this only, which her breath does not reach. And what is her posture counts for
# less, so that it may go at 12 degrees a second and be 21 behind, which is made good as soon as 14 otherwise. No posture turns her aside, so
# that is a look and counts in full.
SETS_OUT_ONCE, LIGHT = 4., np.array([.65, .65, 1., 1., 1., 1., .65, .65, .65])
FALL_S = 1.  # one go down with a slow start and a quick end
RISES = np.array([0., -.001, 0., 0., 0., 0., 0., 0., 1.])  # metres that her face rises, six centimetres in front of where she nods
STANDS = 8  # ticks at rest at the end of the plan that say it has arrived


def motors(ik):
    """(10, 9): what a degree or a metre on each axis turns, about where the head usually is. The six legs, and in degrees as they are the
    torso, which has a motor of its own, and the head, because a turn of the head that is plain to see can be a small one for the legs."""
    def legs(row):
        (cr, cp, cw), (sr, sp, sw) = np.cos(np.radians(row[:3])), np.sin(np.radians(row[:3]))
        pose = np.array([[cw * cp, cw * sp * sr - sw * cr, cw * sp * cr + sw * sr, row[6]],
                         [sw * cp, sw * sp * sr + cw * cr, sw * sp * cr - cw * sr, row[7]], [-sp, cp * sr, cp * cr, row[8]], [0., 0., 0., 1.]])
        return np.degrees(ik(pose, body_yaw=math.radians(row[3]))[1:])
    usual, out = np.array([0., -12., 0., 0., 0., 0., .005, 0., .002]), np.zeros((10, 9))
    for i in SHELL:
        step = np.where(np.arange(9) == i, .1 if i < 4 else .0001, 0.)
        out[:6, i] = (legs(usual + step) - legs(usual - step)) / (2 * step[i])
    out[6:, :4] = np.eye(4)
    return out


def _way(offset, speed, takes, s):
    """What is left of an offset, and how fast it goes, ``s`` seconds after it had this size and speed, if it is gone after ``takes``."""
    u, v = min(s / takes, 1.), speed * takes
    left = 1 - u
    return left**3 * (offset * (1 + 3 * u + 6 * u * u) + v * u * (1 + 3 * u)), left * left * (v * (1 + 2 * u - 15 * u * u) - 30 * u * u * offset) / takes


def _fall(offset, takes, s):
    """The same from where she stands, with a slow start and a quick end: its time goes squared."""
    u = min(s / takes, 1.)
    left, speed = _way(offset, np.zeros(9), takes, takes * u * u)
    return left, 2 * u * speed


class Glide:
    """Call it on every tick. It gives the row to send in place of the first of those that are planned from now on, a tick apart."""

    def __init__(self, ik):
        self.motors, self.goes = motors(ik), 0
        self.mode, self.since, self.way = "with", 0., None  # with the plan, or at rest, on a go, or about to join the plan again
        self.now = 0.  # of the last tick. Then she was sent here, this fast, and the same of the plan
        self.at, self.speed, self.plan, self.pace = np.zeros((4, 9))
        self.counts = 1.  # what of a pose counts in full. With ``once`` her posture does not

    def wait(self, lost):
        """The loop stood still for so long, and she and the plan did too."""
        self.since, self.now = self.since + lost, self.now + lost

    @property
    def owes(self):
        return self.mode != "with"

    def seize(self, axes):
        """From now on the plan goes on from where she really is on ``axes`` (a mask), because of a stop, a hold or somebody else."""
        if not self.owes:
            return
        rest = np.isin(np.arange(9), SHELL) & ~axes
        if rest.any():
            self._join(self.now, (self.at - self.plan) * rest, (self.speed - self.pace) * rest, JOIN_S)
        else:
            self.mode = "with"

    def size(self, rows):
        """How large each of these differences between poses is: the most that anything turns for it, in degrees."""
        return abs(rows @ self.motors.T).max(axis=-1)

    def owed(self, ticks):
        """(ticks, 9): how far she will be from the plan from now on if she makes it good at once."""
        offset, speed = self.at - self.plan, self.speed - self.pace
        return np.stack([_way(offset, speed, self._soon(offset), DT * i)[0] for i in range(ticks)])

    def _soon(self, offset):
        """In how many seconds an offset is made good underneath something quick."""
        return max(JOIN_S, self.size(offset * self.counts) / MOST)

    def _join(self, since, offset, speed, takes):
        self.mode, self.since, self.way = "join", since, (offset, speed, takes)

    def _go(self, since, rows, left, falls=False):
        """Set off to where the plan will be when she arrives. Whoever is on her way already gets there sooner rather than too far."""
        there = rows[min(round((FALL_S if falls else GO_S) / DT), left)]
        speed, far = self.size(self.speed), self.size(there - self.at)
        takes = FALL_S if falls else GO_S if speed < STILL else min(GO_S, max(.3, 2.5 * far / speed))
        self.mode, self.since, self.way, self.goes = "go", since, (self.at - there, self.speed, takes, there, falls), self.goes + 1

    def __call__(self, now, rows, until, ends=0., breath=None, *, once=False, falls=False):
        """``until`` is how many ticks from now on she may rest and go in at all, because nothing plays and nobody holds her. ``ends`` is in
        how many seconds a long slow way is over, if the plan is on one: that is gone at its end, all of it. ``breath`` is what of the rows
        is her breath, if that is to stay as it is while there is nothing else. With ``once`` a long slow way is one single go, and with
        ``falls`` one down goes like something that falls."""
        plan, before, offset, speed = rows[0], self.now, self.at - self.plan, self.speed - self.pace
        pace = (plan - self.plan) / max(now - before, DT / 2)
        self.now, self.plan, self.pace = now, plan, pace
        self.counts, once = LIGHT if once else 1., once and ends > 0
        steps, counts = np.diff(rows, axis=0), self.counts if once else 1.
        speeds = self.size(steps) / DT
        quick = np.flatnonzero(self.size(steps * counts) / DT >= CREEPS)
        left = min(until, int(quick[0]) if len(quick) else len(speeds))  # ticks until something quick begins, as far as is known
        falls = falls and self.mode == "rest" and ends > 0 and (rows[-1] - self.at) @ RISES < 0
        long = ends > (FALL_S if falls else GO_S)
        breathes = breath is not None and not long and self.size(np.ptp(rows - breath, axis=0)) < APART
        if self.mode == "with":
            if left * DT < LEAST_S or breathes or speeds[:left].max() < STILL and not long:
                return plan.copy()
            self.at, self.speed = plan.copy(), (rows[1] - plan) / DT
            self.pace = self.speed
            if self.size(self.speed) < (SETS_OUT_ONCE if once else SETS_OUT):
                self.mode, self.speed = "rest", np.zeros(9)
            else:
                self._go(now, rows, left)
        elif self.mode != "join" and left * DT < JOIN_S or self.mode == "rest" and breathes:
            self._join(before, offset, speed, GO_S if left * DT > GO_S else self._soon(offset))
        if self.mode == "rest":
            moves = np.flatnonzero(speeds >= STILL)
            arrives = int(moves[-1]) + 1 if len(moves) else 0
            behind = self.size(plan - self.at)
            if long and self.size((plan - self.at) * counts) < MOST:
                pass  # its end is soon enough
            elif behind > OWED or arrives <= min(len(speeds) - STANDS, GO_S / DT) and self.size(rows[arrives] - self.at) > NEAR:
                self._go(before, rows, left, falls)
            elif not arrives and behind <= NEAR:  # the plan stands there too
                self.mode = "with"
                return plan.copy()
        if self.mode == "go":
            offset, self.speed = _fall(self.way[0], self.way[2], now - self.since) if self.way[4] else _way(*self.way[:3], now - self.since)
            self.at = self.way[3] + offset
            if now - self.since >= self.way[2]:
                self.mode, self.speed = "rest", np.zeros(9)
        elif self.mode == "join":
            offset, speed = _way(*self.way, now - self.since)
            self.at, self.speed = plan + offset, pace + speed
            if now - self.since >= self.way[2]:
                self.mode = "with"
                return plan.copy()
        out = plan.copy()
        out[SHELL] = self.at[SHELL]
        return out
