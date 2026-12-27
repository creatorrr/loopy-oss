"""Company: Loopy's body follows the person it is with, a moment later, a little smaller and never exactly.

``MotionStream`` makes one as ``stream.mirror`` and adds its offsets under gestures and over idle life.
Without anybody to follow it adds nothing. Feed it as things arrive:

    mirror.see(name, Look(...))              every picture of every person in view, in order
    mirror.hear(now, level, speech, rise)    every tick: the room without Loopy's own voice

Signals. Plain attributes that a controller may set at any moment, each effective at the next refresh:

    who        name of the person to keep company with, "" for nobody (default "")
    strength   0 to 1, how much of it to do. 0 switches it off (default 1)
    lead       whether Loopy may add small variations of its own and wait for an answer (default True)
    names      {track: name}, for a request that knows somebody by a track (default empty)

A stop, a hold, a freeze and a gesture somebody asked for silence it by themselves. A gesture takes over the axes
it uses, and in a tender or sad mood company is slower and smaller. Beside somebody who only sits there it comes to
rest by itself, see ``Rest``. ``copy(about)`` begins the copying game: until ``copy(None)`` it goes along with that one
person, fully, whatever ``who`` and ``strength`` say.

What rules can read:

    coupling   Coupling(following, leading), 0 to 1 each, over the last eight seconds: how well Loopy has followed
               them, and how well they have followed what Loopy did of its own accord
    led        its latest variation, Led(at, kind, side, taken_at). ``taken_at`` is when the person took it up, or None
    lively     0 to 1, how much the person moves and talks
    ride       ``ride.Ride``: whether they glide about on their chair, and what that does to Loopy
    turn(now)  for the copying game: their last finished head movement as a clip, larger, or None if it was answered
               or going along has shown it already. ``shown`` is when the last one of those was over
    rhythm(now)  the rhythm just tapped, as a clip with as many beats and the same gaps, or None

Everything is as in a mirror, in the robot's own signs: roll positive to Loopy's right, pitch positive down, yaw
and side positive to Loopy's left. So one number describes the person and the Loopy that mirrors them.
"""

from __future__ import annotations

import math
import random
from collections import deque
from itertools import islice
from typing import NamedTuple

import numpy as np

from loopy.motion.ride import Ride

HZ = 50
ROLL, PITCH, YAW, BODY, RIGHT, LEFT, X, Y, Z = range(9)


class Look(NamedTuple):
    """One sighting of a head, turned back into the room with the pose the camera had at that moment."""

    at: float  # when the picture was taken
    roll: float  # degrees. Only changes matter, so any zero will do
    pitch: float
    yaw: float
    side: float  # metres from where Loopy looks when it faces forward
    distance: float  # metres. NaN for these two when the edge of the picture cuts the face
    broad: float = math.nan  # the shoulders, as a share of their usual breadth: 0 from the side


class Coupling(NamedTuple):
    following: float = 0.
    leading: float = 0.


class Led(NamedTuple):
    at: float
    kind: str  # tilt or nod
    side: float  # 1 to the right, -1 to the left
    taken_at: float | None = None


class Echo:
    """A movement to give back, with what ``MotionStream`` asks of a recorded clip. It plays once, at its own pace."""

    rate, tempo, beats, first_beat, accents, clear, stays = (1., 1.), 0., 0, 0., (), 1., False

    def __init__(self, name, rows):
        self.id, self.rows, self.seconds = name, rows, (len(rows) - 1) / HZ
        self.lead = ("roll", "pitch", "yaw")[int(np.argmax(np.ptp(rows[:, :3], axis=0)))]

    def sample(self, second):
        at = min(max(second, 0.), self.seconds) * HZ
        i = min(int(at), len(self.rows) - 2)
        return self.rows[i] + (at - i) * (self.rows[i + 1] - self.rows[i])


# A person's row: roll, pitch, yaw, side, and how much nearer than usual, as the logarithm of the distances.
CALM = np.array([2.2, 3.2, 2.6, .03, .12])  # less than this is as good as nothing: breath, and what the eyes get wrong for a while
FAR = np.array([np.inf, np.inf, np.inf, .16, .4])  # and from here on it is no sway or lean but a walk, which is for the gaze to follow
MARKED = np.array([8., 7., 9., .05, .16])  # and this much is a movement somebody made
DRIFT = np.array([.5, .5, 1.5, .004, .004])  # a second: how fast what is usual for somebody changes
SLIGHT = 5.  # times as fast for the little that nobody would call a movement
KEEN, KEEN_S = .5, 1.2  # a small nod counts for more just after a large one
SETTLE_S = 4.  # and somebody who has moved to another place is at home there after about this long
MEET_S, MET_S, KNOWN_S = .6, 3., 4.  # first find out how somebody holds their head, and be quick to think again for a while
CALM_S, HELD_S = .7, .4  # a movement is over after this long without one, and sooner in a pose held still
LONGEST_S, OVERLOOKED_S = 4., 1.3  # what goes on for longer counts as several, and so nothing long is missed altogether
STALE_S, FADE_S = .35, .8  # somebody lost from view is held this long and then let go
KEEP_S = 10.
AWAY_S = 45.  # Loopy itself looks elsewhere for up to half a minute, and nobody has gone then
LEANS = 10  # pictures for which somebody's tilt still has the roll of Loopy's head
LEAP, LEAP_DEG = 180., 12.  # degrees a second, and at the least. No head gets farther between two pictures, but a blurred one may be read so

REST_S, RESTED_S = 4., 1.5  # so long after the last word or gesture company begins to rest, and by then it does
UNNOTICED = np.array([5., 5.5, 6.5, .05, .22])  # in place of CALM then, and with a plainer edge
DOUBTS = 3  # pictures of which the middle one is believed then
ENOUGH = 1.7  # marked movements. More of one says nothing more, and would hide how little of it counts
WEARY, GLANCED, LEAST, FRESH_S = .55, .9, .05, 90.  # what is left of the attention after a look elsewhere and after a single nod, the least of it, and how soon all of it is back
TRUSTED = .45  # and as long as so much is left, any movement keeps company awake
NOD_S, NEXT_NOD_S = .8, 1.2  # a nod has come back by then, and so soon after it another one would follow
YIELD_S = .25  # to let go of somebody who has gone on looking elsewhere, or to turn to them again

NEXT_S = .06  # a new picture follows within this
LATE_S = .5  # after them, by command. Any sooner would have to guess, since a picture is that old when it is used
LATER_S = .13  # and up to this much more, differently for each movement
SERVO_S = .2  # the head is where it was sent this much later
STEP_S, STEPS_S = (.38, 2.2), 6.  # the length of one beat of somebody who moves to a rhythm, and how far back to look for it
EVEN, SWING, GRID_S = .7, .22, 1 / 30  # how alike two beats must be, and how large in marked movements, to be a rhythm
SHIFT = .7  # seconds a second by which it falls into step
# Nods and shakes are quick, the rest is slow enough to be rid of more of the jitter.
SOFT_S = .13, .075, .075, .13, .2
TENDER_SOFT, TENDER_LATE_S, TENDER_SIZE = 2, .3, .55
MISS = .1  # share of movements that go by unanswered
PLAIN_TO_SEE = 1.4  # unless they are this large, in marked movements
SIZES = .75, 1.1
SHARE = np.array([1.25, 2.2, 1.2])  # of roll, pitch and yaw. Friction swallows a good part of a nod
MOST = np.array([18., 17., 15.])
BOB = .9  # the ears lean out with a nod
TALL_M, DIP_M = .010, .013  # with company it sits up, and a nod drops the head from there. A room sees that better than the chin
TALL_S = 1., 6.  # it takes so long, and as long to sink again, or it would bob whenever they look elsewhere
SWAY_ROLL, SWAY_Y, LEAN_X, MOST_M = -45., .12, .1, .008  # degrees or metres for each of theirs

EAR_LATE_S, EAR_DEG = .2, 30.
VOICE_DB = 22.  # from the quietest to the loudest somebody speaks
SPOKEN = .3  # and more than this is a word
HIT_DB, APART_S = 5., .1  # a sudden rise is a stressed syllable or a tap
RHYTHM_S = 1.3  # a longer gap ends a rhythm

LARGER, PLAIN, WHOLE = 1.7, 2., 2.5  # a copy's size for a movement's, and its least and greatest in marked movements
GIVEN = np.array([5., 6., 9.])  # degrees by which going along has given a movement back, of which friction hides some
ARRIVES_S = .3  # and so long after it is as late as usual, the last of it has been sent
FLICK, DIP = (225., 2100.), (62., 800.)  # degrees a second, and per second squared, that an ear or the head can spare for a beat

COUPLED = .4  # following better than this for a while, Loopy tries something of its own
LEAD_AFTER_S, LEAD_EVERY_S, AGAIN_S, ANSWER_S, ALIKE = 5., (14., 26.), (5., 8.), 3.4, .8  # sooner again when it was taken up, and Loopy has answered that
LEADS = dict(tilt=(ROLL, 9.), nod=(PITCH, 9.))


def _kernels(soft):
    """One smoothing window for each part of a person's row, equally long."""
    t = np.arange(-round(2.5 * max(soft) * HZ), round(2.5 * max(soft) * HZ) + 1) / HZ
    w = np.exp(-(t[:, None] / np.array(soft))**2 / 2)
    return w / w.sum(axis=0)


KERNELS = {False: _kernels(SOFT_S), True: _kernels([TENDER_SOFT * s for s in SOFT_S])}


def _plain(x, calm=CALM, edge=4):
    """Small deviations vanish and large ones stay, without a step in between."""
    return x**(edge + 1) / (x**edge + calm**edge)


def _bend(x, most):
    return most * np.tanh(x / most)


def _swell(t, rise, stay, fall):
    """0 to 1 and back, with gentle ends."""
    u = np.clip(np.minimum(t / rise, (rise + stay + fall - t) / fall), 0., 1.)
    return u * u * (3 - 2 * u)


def _beat(t, before, after, size, limits):
    """A stroke that lands at 0, as large as its neighbours and the limits on speed and acceleration leave it."""
    rise, fall = min(.3, .48 * before), min(.34, .48 * after)
    least = min(rise, fall)
    return min(size, limits[0] * least / 1.5, limits[1] * least**2 / 6) * _swell(t + rise, rise, .02, fall)


def _echoed(first, second, lags):
    """0 to 1: how well what one did matches what the other did a few tenths of a second later, if both did enough."""
    first, second = first - first.mean(axis=0), second - second.mean(axis=0)
    much = [math.sqrt((x * x).sum()) for x in (first, second)]
    if min(much) < 1e-3:
        return 0.
    match = sum(np.correlate(b, a, "full") for a, b in zip(first.T, second.T, strict=True))[len(first) - 1:]
    enough = [min(1., m / (.15 * math.sqrt(len(first)))) for m in much]
    return max(0., enough[0] * enough[1] * float(match[lags.start:lags.stop].max()) / (much[0] * much[1]))


def _rhythm(times, off, axis=None):
    """(seconds from one beat to the next, which part of the row keeps it) in somebody's last moments, or None.

    ``axis`` is the part that kept the last beat. It is asked first, or two that move alike would take turns.
    """
    if len(times) < 15 or times[-1] - times[0] < 2 * STEP_S[0]:
        return None
    grid = np.arange(max(times[0], times[-1] - STEPS_S), times[-1], GRID_S)
    x = np.stack([np.interp(grid, times, column) for column in (off / MARKED).T[:4]], axis=1)
    lively = x[-round(2.5 / GRID_S):].std(axis=0)
    axis = int(np.argmax(lively)) if axis is None or lively[axis] < .6 * lively.max() else axis
    x = x[:, axis]
    found = {k: _alike(x[-round(2.2 * k):], k) for k in range(round(STEP_S[0] / GRID_S), min(round(STEP_S[1] / GRID_S), int(len(x) / 2.2)) + 1, 3)}
    best = max(found.values(), default=0.)
    if best < EVEN - .1:
        return None
    # Two beats fit as well as one, so the shortest that nearly fits as well is meant.
    k = next(k for k, v in found.items() if v > best - .1 and v >= max(found.get(k - 3, 0.), found.get(k + 3, 0.)))
    k = max(range(k - 2, k + 3), key=lambda n: _alike(x[-round(2.2 * n):], n))
    if _alike(x[-round(2.2 * k):], k) < EVEN:
        return None
    many = max(1, int(.55 * len(x) / k))  # and over several beats its length shows more exactly
    if many > 1:
        near = {n: _alike(x, n, k) for n in range(many * k - max(1, k // 6), min(many * k + max(1, k // 6), len(x) - k) + 1)}
        n = max(near, key=near.get)
        return (n * GRID_S / many if near[n] > EVEN else k * GRID_S), axis
    return k * GRID_S, axis


def _alike(x, k, slow=None):
    """-1 to 1: how well a signal matches itself ``k`` steps earlier, if it moves enough, leaving out what is slower than ``slow`` steps."""
    slow = slow or k
    x = x - np.convolve(np.pad(x, (slow // 2, slow - 1 - slow // 2), "edge"), np.ones(slow) / slow, "valid")
    one, two = x[k:], x[:-k]
    much = one.std(), two.std()
    if min(much) < SWING or not .5 < much[0] / much[1] < 2.:
        return 0.
    return float((one - one.mean()) @ (two - two.mean())) / (len(one) * much[0] * much[1])


def _idea(led, times):
    """The shape of a variation, 1 at its height."""
    t = times - led.at
    if led.kind == "tilt":
        return led.side * _swell(t, .4, .45, .5)
    return _swell(t, .28, .02, .3) + _swell(t - .64, .28, .02, .3)


class Rest:
    """How much of what somebody does is for Loopy.

    Who speaks, tilts their head or nods more than once wants its company, and it goes along with everything. Some seconds after
    the last of that it is at rest, as an animal is beside somebody who reads. What is small goes unnoticed then. A look down
    or aside is followed at first, because a nod and a shake begin like that, but not for as long as it lasts, the next one
    less, and before long not at all. ``trust`` says how much is left of that for roll, pitch and yaw.
    """

    def __init__(self):
        self.meant_at, self.at, self.came_back_at, self.trust, self.given = None, -math.inf, -math.inf, np.ones(3), np.ones(5)

    def meant(self, at):
        self.meant_at = at if self.meant_at is None else max(at, self.meant_at)

    def tire(self, axis, left):
        self.trust[axis] = max(LEAST, left * self.trust[axis])

    @property
    def depth(self):
        """0 in company to 1 at rest."""
        return 0. if self.meant_at is None else min(1., max(0., (self.at - self.meant_at - REST_S) / RESTED_S))

    def share(self, at, elsewhere):
        """Of each part of somebody's movement, how much counts now. ``elsewhere`` are the parts in which they have turned to something else."""
        dt, self.at = min(max(at - self.at, 0.), .2), at
        self.trust += (1 - self.trust) * dt / FRESH_S
        trust = self.trust if at - self.came_back_at > NEXT_NOD_S else 1.
        counts = np.r_[trust * ~elsewhere, 1., 1.]
        self.given += (1 - self.depth * (1 - counts) - self.given) * (1 - math.exp(-dt / YIELD_S))
        return self.given


class _Person:
    """One head over the last seconds, as the change from how this person usually holds it."""

    def __init__(self):
        self.last = None
        self.times, self.off, self.wanted = (deque(maxlen=round(KEEP_S * 15)) for _ in range(3))
        self.usual, self.meeting, self.keen = None, [], np.zeros(5)
        self.size, self.late, self.speed, self.missed = 1., 0., 0., False
        self.began, self.peak, self.active_at, self.still_since, self.away = None, None, -math.inf, None, False
        self.done = None  # (begin, end, whether it ended in a held pose) of the last movement
        self.answered = -math.inf
        self.beat_axis, self.beat, self.beat_at, self.shift = None, None, -math.inf, 0.  # the length of their beat, and how much later than usual to follow
        self.close = self.game = False  # whether this is who Loopy is with, and whether it was asked to copy them
        self.leapt, self.swings, self.swung_at, self.elsewhere = False, 0, None, np.zeros(3, bool)  # how often this movement has come and gone, since when it is there, and in what they have turned to something else

    def see(self, look, rng, usual_late=LATE_S, rest=None):
        """``rest`` is the ``Rest`` of whoever is with them."""
        at, x = look.at, np.array([*look[1:5], -math.log(look.distance)])
        if self.times and at <= self.times[-1]:
            return
        self.leapt = not self.leapt and self._leaps(at, x)
        if self.leapt:  # the second such picture in a row is believed
            return
        if math.isnan(x[3]):
            if not self.times:
                return
            x[3:], look = (self.usual + self.off[-1])[3:], look._replace(side=self.last.side, distance=self.last.distance)
        if self.times and at - self.times[-1] > 2.:
            self.__init__()
        if self.usual is None:
            self.meeting.append((at, x))
            if at - self.meeting[0][0] < MEET_S:
                return
            self.usual = np.median([row for _, row in self.meeting], axis=0)
        dt = min(at - self.times[-1], .2) if self.times else 0.
        off = x - self.usual
        new = math.exp((self.meeting[0][0] - at) / KNOWN_S)
        home = np.maximum(DRIFT * (1 + 3 * new + SLIGHT * np.exp(-(2 * off / CALM)**2)), abs(off) / SETTLE_S * (0, 0, 0, 1, 1)) * dt
        self.usual = self.usual + np.clip(off, -home, home)
        self.last = look
        self.times.append(at)
        self.off.append(off)
        rest = rest if self.close and not self.game and rest is not None else Rest()  # whoever is copied is never at rest with it
        self._follow(at, rng, rest)
        if rest.depth:  # there is no hurry, and the eyes go wrong for a picture or two
            off = off + rest.depth * (np.median(list(self.off)[-DOUBTS:], axis=0) - off)
        else:
            off = .7 * off + .3 * (self.off[-2] if len(self.off) > 1 else off)
        self.keen = np.maximum(self.keen * math.exp(-dt / KEEN_S), abs(off) > MARKED)
        self._step(at, dt, usual_late, rest)
        known = min(1., (at - self.meeting[0][0]) / MET_S)  # until then a turn of the camera can pass for a lean
        calm = CALM * (1 - KEEN * self.keen)
        off = off if rest.depth == 0 else np.clip(off, -ENOUGH * MARKED, ENOUGH * MARKED)
        moved = _plain(off, calm) if rest.depth == 0 else (1 - rest.depth) * _plain(off, calm) + rest.depth * _plain(off, UNNOTICED, 8)
        self.wanted.append(moved * np.exp(-(off / FAR)**4) * self.size * known * rest.share(at, self.elsewhere))

    def _leaps(self, at, x):
        """Whether the head is farther from where it was than it can have got since."""
        if self.usual is None or not self.times or at - self.times[-1] > .25:
            return False
        return bool(abs(x - self.usual - self.off[-1])[:3].max() > max(LEAP_DEG, LEAP * (at - self.times[-1])))

    def _step(self, at, dt, usual, rest):
        """Fall into step with somebody who moves to a rhythm: a whole beat late looks like no delay at all."""
        if not self.close:
            self.beat = None
        elif at - self.beat_at >= .4:
            off = np.array(self.off)
            found = _rhythm(np.array(self.times), off, self.beat and self.beat_axis)
            self.beat_at, (self.beat, self.beat_axis) = at, found or (None, None)
            if found and found[1] == 3 and np.ptp(np.median(np.lib.stride_tricks.sliding_window_view(off[-30:, 3], 3), axis=1)) > 3 * MARKED[3]:
                rest.meant(at)  # somebody sways, and does not only rock a little
        late = 0. if self.beat is None else math.ceil((usual + SERVO_S) / self.beat) * self.beat - SERVO_S - usual
        self.shift += min(max(late - self.shift, -SHIFT * dt), SHIFT * dt)

    def _follow(self, at, rng, rest):
        """Notice where one movement begins and ends, and whether it was for Loopy."""
        lately = _plain(np.array(list(islice(self.off, max(0, len(self.off) - 8), None)))) / MARKED
        score, half = lately[-3:].mean(axis=0), len(lately) // 2
        size = abs(score[:3]).max()
        self.speed = abs(lately[half:].mean(axis=0) - lately[:half].mean(axis=0)).max() / .27 if half else 0.  # in marked movements a second
        if size > .7:
            self.active_at = at
        clear = abs(np.median(lately[-DOUBTS:, :3], axis=0)).max()
        if self.swung_at is None and clear > 1.:
            self.swings, self.swung_at = self.swings + 1, at
        elif self.swung_at is not None and clear < .5:
            rest.came_back_at = at if at - self.swung_at < NOD_S else rest.came_back_at
            self.swung_at = None
        self.elsewhere &= abs(score[:3]) > .4
        turned = self.away and size > .7 and score[:3] @ self.peak < 0  # over to the other side
        if self.began is None and size > .7 and (not self.away or turned):
            self.began, self.peak, self.still_since, self.away, self.swings = at, score[:3], None, False, int(self.swung_at is not None)
            self.missed = rng.random() < MISS
            self.size = rng.uniform(0., .15) if self.missed else rng.uniform(*SIZES)
            self.late = rng.uniform(0., LATER_S)
            if self.game:  # whoever asked for it waits for each of them
                self.missed, self.size, self.late = False, SIZES[1], 0.
        if self.began is not None and self.swung_at == at and rest.trust[np.argmax(abs(score[:3]))] > TRUSTED:
            rest.meant(at)
        if size < .7 and at - self.active_at > CALM_S:
            self.away = False
        if self.began is None:
            return
        if size > abs(self.peak).max():
            self.peak = score[:3]
        if self.missed and size > PLAIN_TO_SEE:
            self.missed, self.size = False, rng.uniform(*SIZES)
        self.still_since = (self.still_since or at) if self.speed < 1.6 else None
        held = size > .7 and self.still_since is not None and at - self.still_since > HELD_S
        lead = int(np.argmax(abs(self.peak)))
        tilts = lead == ROLL and held and self.swings
        if self.swings > 1 or tilts:  # a nod that goes on, or a tilt that is held
            rest.meant(at)
            rest.trust[ROLL if tilts else slice(None)] = 1.
        elif held or self.swung_at is not None and at - self.swung_at > NOD_S:
            self.elsewhere[lead] = True
        if held or at - self.active_at > CALM_S or at - self.began > (LONGEST_S if self.size > .2 else OVERLOOKED_S):
            self.done = self.began - .4, at - (.3 if held else .5), held
            self.began, self.away = None, held
            if not tilts and self.swings < 2:
                rest.tire(lead, WEARY if self.elsewhere[lead] else GLANCED)

    def path(self, rows, times, tender=False):
        """(n, 5) of ``wanted`` or the like, smoothed, at evenly spaced times. The newest is held for a moment and then let go."""
        windows = KERNELS[tender]
        half = len(windows) // 2
        t = times[0] + np.arange(-half, len(times) + half) / HZ
        u = np.clip((t - self.times[-1] - STALE_S) / FADE_S, 0., 1.)
        keep = 1 - u * u * (3 - 2 * u)
        return np.stack([np.convolve(np.interp(t, self.times, column, left=0.) * keep, w, "valid")
                         for column, w in zip(np.array(rows).T, windows.T, strict=True)], axis=1)


class Voice:
    """How strongly somebody in the room is speaking, and the taps of a rhythm, from one row of hearing a tick."""

    def __init__(self):
        self.times, self.sizes = deque(maxlen=2 * HZ), deque(maxlen=2 * HZ)
        self.loud, self.spoke_at, self.talk, self.rise = -40., -math.inf, 0., 0.
        self.phrases = 0  # how often somebody has begun to speak
        self.stresses, self.taps = deque(maxlen=16), deque(maxlen=16)

    def hear(self, now, level, speech, rise):
        if speech > .5:  # everybody's own loudest counts as loud, wherever they sit
            self.loud += (level - self.loud) * (.08 if level > self.loud else .002)
            self.phrases += now - self.spoke_at > 1.
            self.spoke_at = now
        size = speech * (level > -55.) * min(1., max(0., 1 + (level - self.loud) / VOICE_DB))**1.5
        last = self.energy
        self.times.append(now)
        self.sizes.append(last + (size - last) * (.35 if size > last else .12))
        self.talk += (self.energy - self.talk) / (1.5 * HZ)
        if rise > HIT_DB >= self.rise:
            hits = self.stresses if speech > .5 else self.taps
            if not hits or now - hits[-1] > APART_S:
                hits.append(now)
        self.rise = rise

    @property
    def energy(self):
        """0 to 1, this instant."""
        return self.sizes[-1] if self.sizes else 0.

    @property
    def beats(self):
        """Stressed syllables a second, lately."""
        return sum(self.times[-1] - t < 2. for t in self.stresses) / 2 if self.times else 0.

    def path(self, times):
        return np.interp(times, self.times, self.sizes) * np.exp(-np.maximum(times - self.times[-1], 0.) / .25)


class Mirror:
    """See the module's description. ``rows`` and ``moved`` are for ``MotionStream`` alone."""

    def __init__(self, seed=0):
        self.who, self.strength, self.lead, self.names = "", 1., True, {}
        self.copying, self.shown = None, -math.inf  # the name of whoever a request has it copy, and the end of their last movement that going along has given back
        self.coupling, self.led, self.lively = Coupling(), None, 0.
        self.rng = random.Random(seed)
        self.people: dict[str, _Person] = {}
        self.voice, self.late, self.ride = Voice(), LATE_S, Ride()
        self.did = deque(maxlen=round(KEEP_S * HZ / 4))  # (when, head without gaze, the part of it that was its own idea)
        self.together_since, self.next_lead, self.compared = None, -math.inf, -math.inf
        self.rest, self.tall, self.seen_at = Rest(), 0., -math.inf

    # What arrives.

    def see(self, name, look, now=None):
        """A ``Look`` at somebody. An older one than the last is ignored. ``now`` tells how old pictures are here,
        and so how closely somebody can be followed without guessing. Who is who has been settled before this."""
        if look.at - self.seen_at > AWAY_S:  # somebody new, or back after a while
            self.rest = Rest()
            self.rest.meant(look.at + KNOWN_S)
        self.seen_at = max(self.seen_at, look.at)
        person = self.people.setdefault(name, _Person())
        person.close = person is self.partner
        person.game = person.close and self.copying is not None
        if person.last is None or look.at > person.last.at:
            self.ride.look(name, look)
        if now is not None and (person.last is None or look.at > person.last.at):
            self.late += .03 * (min(.8, max(.1, now - look.at + NEXT_S)) - self.late)
        person.see(look, self.rng, self.late, self.rest)
        for old in [k for k, p in self.people.items() if p.times and look.at - p.times[-1] > KEEP_S]:
            del self.people[old]
        if person is self.partner:
            self._answered(person, look.at)

    @property
    def partner(self):
        """What is known of the person it is with, or None."""
        return self.people.get(self.copying or self.who)

    def hear(self, now, level, speech, rise):
        """One tick of the room: its level in dB, how likely that is speech, 0 to 1, and how much it just rose, in dB."""
        self.voice.hear(now, level, speech, rise)
        if self.voice.energy > SPOKEN:
            self.rest.meant(now)

    # What it adds.

    def rows(self, times, tender=False):
        """(n, 9) offsets for evenly spaced times to come, in pose units."""
        out = np.zeros((len(times), 9))
        person = self.partner
        if self.size() <= 0:
            return out
        out[:, Z] = self.tall * TALL_M
        if person is not None and person.times:
            late = self.late + (person.shift if person.shift > person.late or person.beat else person.late) + TENDER_LATE_S * tender
            path = person.path(person.wanted, times - late, tender)
            out[:, :3] = _bend(SHARE * path[:, :3], MOST)
            out[:, Z] -= DIP_M * out[:, PITCH] / MOST[PITCH]
            bob = BOB * np.maximum(out[:, PITCH], 0.)
            out[:, RIGHT], out[:, LEFT] = -bob, bob
            out[:, ROLL] += _bend(SWAY_ROLL * path[:, 3], 5.)
            out[:, Y] = _bend(SWAY_Y * path[:, 3], MOST_M)
            out[:, X] = _bend(LEAN_X * path[:, 4], MOST_M)
        if self.voice.times:
            loud = EAR_DEG * self.voice.path(times - EAR_LATE_S)
            more, less = (RIGHT, LEFT) if self.voice.phrases % 2 else (LEFT, RIGHT)  # never both alike
            out[:, more] += loud * (1 if more == LEFT else -1)
            out[:, less] += .6 * loud * (1 if less == LEFT else -1)
        out *= self.size() * (TENDER_SIZE if tender else 1.)
        return out + self._own_idea(times)

    def _own_idea(self, times):
        """The variation it is trying, and how pleased it is if somebody takes it up."""
        out = np.zeros((len(times), 9))
        if self.led is None:
            return out
        axis, size = LEADS[self.led.kind]
        out[:, axis] = size * _idea(self.led, times)
        if self.led.taken_at is not None:
            t = times - self.led.taken_at
            out[:, RIGHT] -= 45. * _swell(t, .14, .5, .5)
            out[:, LEFT] += 45. * _swell(t - .08, .14, .5, .5)
            out[:, Z] += .005 * _swell(t, .25, .35, .6)
        return self.size() * out

    def size(self):
        """Half as much company is still to be seen. Friction would swallow half the size."""
        return 1. if self.copying is not None else math.sqrt(min(1., max(0., self.strength)))

    @property
    def resting(self):
        """0 in lively company to 1 beside somebody who has other things to do. Whoever is copied is never at rest with it."""
        return 0. if self.copying is not None else self.rest.depth

    # Whether it works.

    def moved(self, now, head, own):
        """What Loopy's head did besides looking at things: roll, pitch and yaw, and the part that did not follow anyone."""
        person, gap = self.partner, min(.2, now - self.did[-1][0]) if self.did else 0.
        self.tall = min(1., self.tall + gap / TALL_S[0]) if person is not None else max(0., self.tall - gap / TALL_S[1])
        self.did.append((now, *head, *own))
        if person is None or len(person.times) < 15 or self.size() <= 0:
            self.coupling, self.together_since = Coupling(), None
            self.lively += .07 * (self.voice.talk - self.lively)
            return
        busy = max(1.6 * self.voice.talk, person.speed / 2.5 * (now - person.times[-1] < 1.))
        self.lively += .07 * (min(1., busy) - self.lively)
        if now - self.compared >= .4:
            self.compared = now
            self._compare(person, now)
        self._try_something(person, now)

    def _compare(self, person, now):
        grid = np.arange(now - 8.4, now - .4, .1)
        at, did = person.times, np.array(self.did)
        them = np.stack([np.interp(grid, at, c, left=0.) for c in _plain(np.array(person.off)).T[:3]], axis=1) / MARKED[:3]
        whole, own = (np.stack([np.interp(grid, did[:, 0], c, left=0.) for c in did[:, k:k + 3].T], axis=1) / MARKED[:3] for k in (1, 4))
        fresh = _echoed(them, whole, range(3, 11 + round(10 * person.shift))), _echoed(own, them, range(5, 20))
        self.coupling = Coupling(*(round(old + .4 * (new - old), 3) for old, new in zip(self.coupling, fresh, strict=True)))
        if max(self.coupling) < COUPLED:
            self.together_since = None
        elif self.together_since is None:
            self.together_since = now

    def _try_something(self, person, now):
        calm = person.began is None and not person.away and now - person.active_at > .9
        if not (self.lead and self.copying is None and calm and self.together_since is not None and now - self.together_since > LEAD_AFTER_S and now > self.next_lead):
            return
        kind = self.rng.choice(tuple(LEADS))
        self.led = Led(now + .1, kind, self.rng.choice((-1., 1.)))
        self.next_lead = now + self.rng.uniform(*LEAD_EVERY_S)

    def _answered(self, person, at):
        """Whether the person has just done what Loopy tried."""
        led = self.led
        if led is None or led.taken_at is not None or not .9 < at - led.at < ANSWER_S or len(person.off) < 12:
            return
        axis, size = LEADS[led.kind]
        when = np.array(person.times)
        since = when > led.at - .3
        them, when = np.array(person.off)[since, axis], when[since]
        if len(them) < 12:
            return
        them = them - them.mean()
        for lag in np.arange(.4, at - led.at - .5, .1):  # the same thing, later, and not just something
            idea = size * _idea(led, when - lag)
            idea -= idea.mean()
            both, power = them @ idea, idea @ idea
            if both > ALIKE * math.sqrt(power * (them @ them) + 1e-9) and both > .55 * power:
                break
        else:
            return
        if at - led.at > lag + .8:
            self.led = led._replace(taken_at=at + self.late)  # about when the picture of it is here
            self.rest.meant(at)
            self.next_lead = at + self.rng.uniform(*AGAIN_S)
            person.size = min(person.size, .2)  # it is theirs now. Following it in turn would never end

    # Games.

    def copy(self, about):
        """Copy one person, a name or a track, or whoever it is with if that is nobody. Nobody else takes their place until
        another is named. None ends it."""
        if about is None:
            self.copying = None
        elif about in self.names or about in self.people:
            self.copying = self.names.get(about, about)
        else:
            self.copying = self.copying or self.who

    def moving(self):
        """Whether the person is in the middle of a movement."""
        person = self.partner
        return person is not None and person.began is not None

    def leaning(self):
        """Whether the person tilts or sways, or did a moment ago, so that Loopy's head is on its way to one side with them."""
        person = self.partner
        if person is None or not person.wanted or self.size() <= 0:
            return False
        lately = abs(np.array(list(islice(person.wanted, max(0, len(person.wanted) - LEANS), None)))[:, [0, 3]])
        return bool((lately > .6 * MARKED[[0, 3]]).any())

    def _given_back(self, head, begin):
        """Whether going along with a movement that began then has shown it, to the same side and as far as anybody can see."""
        axis = int(np.argmax(abs(head / MARKED[:3]).max(axis=0)))
        ours = [row[1 + axis] - row[4 + axis] for row in self.did if row[0] > begin + self.late]
        return max(ours, default=0.) > GIVEN[axis] if head[:, axis].max() > -head[:, axis].min() else -min(ours, default=0.) > GIVEN[axis]

    def turn(self, now, within=5.):
        person = self.partner
        if person is None or person.done is None or person.done[0] <= person.answered or now - person.done[1] > within:
            return None
        begin, end, held = person.done
        if now < end + self.late + ARRIVES_S:
            return None
        person.answered = begin
        head = person.path(_plain(np.array(person.off)), np.arange(begin, min(end, begin + 3.5) + .5 / HZ, 1 / HZ))[:, :3]
        if self._given_back(head, begin):
            self.shown = end
            return None
        person.size = 0.  # the copy is the answer to this movement
        peak = abs(head / MARKED[:3]).max()
        head *= min(max(LARGER * peak, PLAIN), WHOLE) / max(peak, 1e-6)
        rows = np.zeros((len(head), 9))
        rows[:, :3] = head
        last = rows[-1:]
        back = 1 - _swell(np.arange(1, round(.55 * HZ) + 1) / HZ, .55, 1., .1)[:, None]
        rows = np.concatenate([rows, *([np.repeat(last, round(.5 * HZ), axis=0)] if held else []), last * back])
        first = 1 - _swell(np.arange(len(rows)) / HZ, .3, 99., 1.)[:, None]
        rows -= rows[:1] * first  # it starts from where Loopy is
        ear = np.linalg.norm(rows[:, :3] / MARKED[:3], axis=1)
        rows[:, RIGHT], rows[:, LEFT] = -7. * ear, 7. * ear
        return Echo(f"copy@{begin:.2f}", rows)

    def rhythm(self, now):
        taps = list(self.voice.taps)
        while taps and any(b - a > RHYTHM_S for a, b in zip(taps, taps[1:], strict=False)):
            taps.pop(0)
        if len(taps) < 2 or now - taps[-1] > 6.:
            return None
        self.voice.taps.clear()
        at = .4 + np.array(taps) - taps[0]  # a breath first
        t = np.arange(0., at[-1] + .7, 1 / HZ)
        rows = np.zeros((len(t), 9))
        for i, beat in enumerate(at):
            # The ears take turns, which gives each twice as long, and the head marks every beat it has time for.
            axis, out = (LEFT, 1.) if i % 2 == 0 else (RIGHT, -1.)
            rows[:, axis] += out * _beat(t - beat, beat - at[i - 2] if i > 1 else 1., at[i + 2] - beat if i + 2 < len(at) else 1., 55., FLICK)
            rows[:, PITCH] += _beat(t - beat + .03, beat - at[i - 1] if i else 1., at[i + 1] - beat if i + 1 < len(at) else 1., 16., DIP)
        return Echo(f"rhythm@{taps[0]:.2f}", rows)
