"""How the body moves to music: one dance for a song, which grows and changes its moves from phrase to phrase. No two songs are danced alike.

``Dancer`` takes the beats as they are heard and says for any moments to come how far the dance takes the body from where
it would otherwise be. It keeps counting while something else interrupts the dance, so afterwards it goes on where the
song is. Rows are in ``FIELDS`` order, degrees then metres.
"""

from __future__ import annotations

import math
import random
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from loopy.motion.expression import FIELDS, SLEW

ROLL, PITCH, YAW, BODY, RIGHT, LEFT, X, Y, Z = range(9)
EARS = (RIGHT, LEFT)
# Shares of the writer's speed and of the engine's acceleration that a dance may use. A move that asks for more is planned smaller.
TOP = .84 * np.array([SLEW[f] for f in FIELDS])
PUSH = np.array([640., 640., 640., 290., 1900., 1900., 1., 1., 1.])


class Beat(NamedTuple):
    """The music as heard so far: when a beat is expected, on the writer's clock, and the gap to the next.

    ``heard`` may tell how hard the last half beats sounded, 0..1, oldest first. The last one is half a beat before ``at``.
    ``build`` is the chance that the song is building up to something, ``drop`` when everything last came crashing in, and
    ``sure`` whether this is the beat at all. ``bar`` is when the next bar begins, in a song that counts to three.
    """

    at: float
    period: float
    heard: tuple[float, ...] = ()
    build: float = 0.
    drop: float = -math.inf
    sure: float = 1.
    bar: float | None = None


def beat_of(person, now):
    """The beat that somebody keeps with their own head, as ``loopy.motion.mirror`` has followed it, or None. Each nod is one, and each end
    of a sway or a shake."""
    if person is None or not person.beat or now - person.times[-1] > THEIRS_S:
        return None
    cycle, times = person.beat, np.array(person.times)
    x = np.array(person.off)[:, person.beat_axis]
    late = times > times[-1] - 2.1 * cycle
    x = x[late] - x[late].mean()
    highest = -cycle * np.angle((x * np.exp(-2j * np.pi * times[late] / cycle)).sum()) / (2 * np.pi)
    period = cycle if person.beat_axis == PITCH else cycle / 2
    while period < 60 / 190:
        period *= 2
    return Beat(float(highest + period * math.ceil((now - highest) / period)), period)


def _reach(roll=0., pitch=0., yaw=0., body=0., y=0., z=0.):
    return np.array([roll, pitch, yaw, body, 0., 0., 0., y / 1000, z / 1000])


class Move(NamedTuple):
    """What the body does for a phrase, as far as it goes at full size. It counts in beats of the dance, which are every second
    beat of a fast song."""

    dip: np.ndarray  # chin and neck go down this far on every one of them
    side: np.ndarray  # and from the left to the right from each to the next
    flap: float = 0.  # degrees that the ears go out in turn, one on each beat of the song
    both: float = 0.  # degrees that both go out with each dip
    quick: str = ""  # what goes on every beat of a fast song although the rest takes two: the "dip" or "all" of it
    up: float = 0.  # degrees that the chin comes up between two dips, above where it looks
    around: float = 0.  # degrees that it goes down on the way to the right and up on the way back, so that the head draws a circle
    wide: bool = False  # from one side to the other in two beats and not in one, while it dips on each of them


# About the largest that the shell leaves room for while Loopy looks up at somebody. Two things make that room: a chin that comes up does so
# only while the head is straight, and a head that leans to one side looks to the same side.
NONE = _reach()
STEP = Move(_reach(pitch=14, z=12), _reach(roll=-14, y=11, yaw=20, body=14), flap=66, quick="dip", up=3.5)
SHIMMY = Move(_reach(pitch=9, z=10), _reach(roll=-12, y=10, yaw=13, body=8), flap=56, quick="all", up=1.)
BANG = Move(_reach(pitch=20, z=12), _reach(yaw=6, body=5), both=80, quick="dip", up=7.)
TWIST = Move(_reach(pitch=12, z=12), _reach(roll=-5, y=5, yaw=28, body=20), both=70, quick="dip", up=3.)
ROLL_ROUND = Move(_reach(z=8), _reach(roll=-14, y=11, yaw=12, body=10), flap=66, up=-4., around=6.)
HIPS = Move(_reach(pitch=10, z=12), _reach(roll=10, y=11, yaw=-6, body=23), flap=66, quick="dip", up=2.)  # the torso swings, and the head stays with whoever is there
SHOULDERS = Move(_reach(pitch=12, z=12), _reach(roll=-16, y=11, yaw=17, body=10), both=66, quick="dip", up=2.)
HOP = Move(_reach(pitch=13, z=15), _reach(roll=-3, y=3, yaw=6, body=5), both=90, quick="dip", up=4.)  # straight up and down
BANG_ROUND = Move(_reach(pitch=18, z=12), _reach(roll=-15, y=11, yaw=22, body=15), flap=70, quick="dip", up=6., wide=True)  # headbanging, to one side and the other
LOOK_ROUND = Move(_reach(pitch=13, z=12), _reach(roll=-14, y=10, yaw=28, body=21), flap=70, quick="dip", up=3., wide=True)
SWAY = Move(_reach(pitch=7, z=6), _reach(roll=-15, y=10.5, yaw=17, body=9), flap=36)
SWAY_ROUND = Move(_reach(pitch=5, z=6), _reach(roll=-9, y=8, yaw=20, body=15), flap=36)
SWAY_LOW = Move(_reach(pitch=11, z=9), _reach(roll=-11, y=8, yaw=10, body=6), both=44)
SWAY_TURN = Move(_reach(pitch=5, z=7), _reach(roll=-6, y=6, yaw=22, body=19), flap=46)
SWAY_LEAN = Move(_reach(pitch=4, z=6), _reach(roll=-16, y=11, yaw=8, body=4), both=30)
SOFT = Move(_reach(pitch=4, z=3), _reach(roll=-10, y=7, yaw=11, body=6), flap=12)
WALTZ = (Move(_reach(pitch=9, z=12), _reach(roll=-15.5, y=10.5, yaw=17, body=10), flap=46, quick="dip"),  # from one bar to the next
         Move(_reach(pitch=7, z=12), _reach(roll=-9, y=8, yaw=20, body=15), flap=46, quick="dip"),
         Move(_reach(pitch=13, z=12), _reach(roll=-10, y=8, yaw=10, body=7), both=60, quick="dip"),
         Move(_reach(pitch=7, z=12), _reach(roll=-5, y=6, yaw=22, body=19), both=46, quick="dip"))
FLAP = Move(NONE, NONE, flap=52)
CLAP = Move(NONE, NONE, both=52)
RIPPLE = Move(NONE, NONE, flap=34, both=24)
BOUNCE = Move(_reach(pitch=4, z=8), NONE, quick="all")  # under a greeting, which does not cost it the beat


class Dance(NamedTuple):
    quickest: float  # seconds: to a faster song the body goes at half time
    phrases: tuple[tuple[Move, int], ...]  # what there is, the first to begin with, and how wild each is from 1 to 3
    widest: Move  # which of them comes after a drop


class Phrase(NamedTuple):
    """A move as it is danced for one phrase."""

    which: int  # of ``MOVES``
    turned: bool = False  # it begins on the other side, and goes round the other way
    swaps: bool = False  # ears that go in turn go together, and the other way round
    ends: str = ""  # "pose": it ends standing still, on an accent. "ears": and meanwhile the ears have the beat to themselves


MOVES = (SOFT, SHIMMY, STEP, BANG, TWIST, ROLL_ROUND, SWAY, SWAY_ROUND, FLAP, CLAP, BOUNCE, *WALTZ, HIPS, SHOULDERS, HOP, BANG_ROUND, LOOK_ROUND, SWAY_LOW, SWAY_TURN, SWAY_LEAN, RIPPLE)
# What each of them is, as a skill and in words for somebody who asks "what was that move?"
SAID = (("sway", "a soft sway"), ("groove", "a shimmy"), ("groove", "big side steps"), ("headbang", "headbanging"), ("groove", "the twist"), ("groove", "rolling the head round"),
        ("sway", "swaying side to side"), ("sway", "swaying round"), ("antenna_dance", "ears in turn"), ("antenna_dance", "clapping the ears"), ("groove", "bouncing"), ("sway", "a waltz"), ("sway", "a waltz, round and round"),
        ("sway", "a waltz with bows"), ("sway", "a waltz, turning"), ("groove", "swinging the hips"), ("groove", "ear to shoulder"), ("groove", "hopping"), ("headbang", "headbanging from side to side"),
        ("groove", "looking round to the beat"), ("sway", "swaying with deep bows"), ("sway", "turning from side to side"), ("sway", "leaning from side to side"), ("antenna_dance", "ears like a wave"))
LIVELY = (TWIST, 2), (SHIMMY, 2), (ROLL_ROUND, 1), (HIPS, 1), (SHOULDERS, 2), (HOP, 3), (LOOK_ROUND, 2), (BANG_ROUND, 3)
DANCES = {
    "groove": Dance(.68, ((STEP, 3), (BANG, 3), *LIVELY), BANG),
    "headbang": Dance(.8, ((BANG, 3), (STEP, 3), *LIVELY), BANG),
    "sway": Dance(.7, ((SWAY, 2), (SWAY_ROUND, 2), (SWAY_LOW, 3), (SWAY_TURN, 2), (SWAY_LEAN, 1)), SWAY_LOW),
    "antenna_dance": Dance(.4, ((FLAP, 2), (CLAP, 2), (RIPPLE, 1)), CLAP),
}
WALTZES = tuple(zip(WALTZ, (2, 1, 3, 2), strict=True))
RISES = 3, 2, 1, 3  # how wild the phrases of a verse are to be: it begins with something big, lets go, and comes back to end with a bang
AGAIN_S = 60.  # no move comes back sooner than this, as long as there is another
TURNED, SWAPPED = .5, .3  # how often a move is danced the other way round, and with the ears the other way
ENDS = .75, .2  # how often the last phrase of a verse ends in a break, and any other but the first of a song
BREAKS = dict(pose=1, ears=2)  # beats of the dance that this takes
SOLO = 1.3  # how much farther than in their own dance the ears go when they have it to themselves
WEAK = .45  # share of a dip on the second and third beat of a waltz
PHRASE, OVER_S = 16, .5  # beats of the song, and the seconds in which one move goes over into the next
FACES = 0., 16., 0., -16.  # degrees that head and torso turn aside for a phrase. In between it looks at whoever is there again
HIT = 26.  # degrees more that both ears go out on the first beat of a phrase
GROWS = 8, .8  # beats of the dance after which it is at full size, and the share of that it begins with
FORGET_S = 9.  # a song that has been silent for longer is over, and the next beat begins another dance
SURE, DOUBT = .5, .3  # from here on it dances to a beat, and one below this that comes from elsewhere it does not follow
CAREFUL = 8  # beats of the song after which it dances to a beat it is not sure of as well. Until then it only sways, and makes no show of it
HARDLY = .15, 1 / 3  # a beat less sure than this may be none at all, as in a long soft beginning, and each of those counts so much
ASTRAY_S = 4.  # it goes on at its own pace for so long, while the music seems to have lost its beat
MEEK = .7  # share of its size while it is quite unsure
THEIRS_S = 1.2  # somebody seen dancing this lately still does
SOFT_S = 1.35  # from one side to the other when nobody hears a beat at all
TENSE = .5  # above this chance of a build-up it holds back
HELD, LOW = .35, _reach(pitch=5, z=-6)  # with this share of its size, crouched, and the ears laid out
LET_GO, BURST = 4, 1.3  # beats of the dance after a drop in which it goes as far as it can
# On the fitted plant a swing or a dip lands this much sooner than a lasting move, and the ears, which are light, sooner still.
SWING_EARLY_S, EARS_EARLY_S = .05, .125
QUICK_S = dict(dip=.58, all=.45)  # what the head does on every beat of a faster song friction and the motors swallow, so there it takes two, and goes deep
HIGH = .0115  # metres: between dips the neck stands as high as it can


def _shape(phrase, beats, ears, step, period):
    """(n, 9): where the move is at these beats of the dance, one every ``period`` seconds. ``step`` beats of the song go into each."""
    move = MOVES[phrase.which]
    b, e, fast = beats[:, None], ears[:, None], step if period / step > QUICK_S.get(move.quick, 0.) else 1
    flap, both = (move.both, move.flap) if phrase.swaps else (move.flap, move.both)
    down = (1 + np.cos(2 * np.pi * b * (fast if move.quick else 1))) / 2
    if step == 3:
        down = down * (WEAK + (1 - WEAK) * (1 + np.cos(2 * np.pi * b)) / 2)
    out = move.dip * down + move.side * np.cos(np.pi * b * (fast if move.quick == "all" else .5 if move.wide else 1))
    out[:, PITCH] += move.around * np.sin(np.pi * b[:, 0]) - move.up
    out[:, Z] = HIGH * (move.dip[Z] > 0) - move.dip[Z] * down[:, 0]
    each, together = np.cos(np.pi * step * e[:, 0]), both * (1 + np.cos(2 * np.pi * e[:, 0] * (fast if move.quick else 1))) / 2
    out[:, LEFT] = flap * (1 + each) / 2 + together
    out[:, RIGHT] = -flap * (1 - each) / 2 - together
    if phrase.turned:
        out = out[:, OTHER] * WAY
    return out


OTHER, WAY = [ROLL, PITCH, YAW, BODY, LEFT, RIGHT, X, Y, Z], np.array([-1., 1., -1., -1., -1., -1., 1., -1., 1.])


@lru_cache(maxsize=1024)
def _room(phrase, period, step):
    """(9,): the size at which each axis of a move is as fast as it may be."""
    b = np.arange(0., 4., .02)
    rows = _shape(phrase, b, b, step, period)
    speed = np.gradient(rows, .02 * period, axis=0)
    return np.minimum(TOP / np.maximum(abs(speed).max(axis=0), 1e-9), PUSH / np.maximum(abs(np.gradient(speed, .02 * period, axis=0)).max(axis=0), 1e-9))


def _which(move):
    return next(k for k, m in enumerate(MOVES) if m is move)


class Dancer:
    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.lately = {}  # when each of the moves was last danced, also to the songs before
        self.forget()

    def forget(self):
        """The song is over."""
        self.pulse, self.step, self.count = None, 1, 0  # when the next beat of the dance is and the gap to the one after, beats of the song in each, and its number: even ones are to the left
        self.kind, self.first, self.plan, self.danced, self.tense, self.let_go = "", 0, [], 0., 0., -math.inf  # the plan has every phrase since the first
        self.soft, self.alone = True, False  # whether it only sways, and whether that is at a pace of its own
        self.tried, self.astray, self.sure = 0, None, 0.  # beats it has swayed to one that it was not sure of, since when that has been elsewhere, and how sure it has been lately
        self.heard_at, self.drop, self.last = -math.inf, -math.inf, -math.inf  # when a beat was last heard, a drop, and anything at all

    # What is heard.

    def listen(self, now, beat, skill):
        """Take the beat as heard now. ``skill`` is the dance the body is busy with, or "" while it does something else."""
        if beat is None and now - self.heard_at > FORGET_S and not (skill and self.alone):
            self.forget()
        before = self.pulse and self.count + (now - self.pulse.at) / self.pulse.period
        self.heard_at = self.heard_at if beat is None else now
        if skill and skill != self.kind:
            self.plan, self.kind = self.plan[:self._at(now) + 1] if self.pulse else [], skill
        if beat is None and skill:
            self._sway_on(now, before)
        elif beat is not None and self.kind:
            self._count(now, beat, before)
        if skill and not self.soft and now - self.last < 1:
            self.danced += (now - self.last) / self.pulse.period
            self.lately[self._phrase(self._at(now)).which] = now
        self.last = now
        sure = 0. if beat is None else beat.sure
        self.sure = sure if before is None else self.sure + .1 * (sure - self.sure)
        self.tense += .3 * ((0. if beat is None else beat.build) - self.tense)
        if beat is not None and beat.drop > self.drop:
            self.drop, self.tense = beat.drop, 0.
            if now - beat.drop < 2:  # it lets go on the next beat, and a phrase begins there
                self.plan = [Phrase(_which(DANCES[self.kind].widest))] if self.kind and self.step < 3 else []
                self.let_go = self.first = 2 * math.ceil((self.count + (now + .1 - self.pulse.at) / self.pulse.period) / 2) if self.pulse else 0

    def _sway_on(self, now, before):
        """From side to side at a pace of its own, on from wherever it is."""
        self.soft = True
        if not self.alone or self.pulse is None:
            at = math.ceil(before) if before is not None else 0
            self.pulse, self.count, self.step, self.alone = Beat(now + (at - before) * SOFT_S if before is not None else now + SOFT_S / 2, SOFT_S), at, 1, True
        while self.pulse.at < now:
            self.pulse, self.count = self.pulse._replace(at=self.pulse.at + SOFT_S), self.count + 1

    def pace(self, kind, beat):
        """Seconds between the beats on which a dance would move, or any other movement to music."""
        return beat.period if kind not in DANCES else self._steps(kind, beat.period) * beat.period

    def _steps(self, kind, period):
        """How many beats of the song go into one of the dance, one or two. A tempo close to the limit must not keep changing its mind."""
        limit = DANCES[kind].quickest * (1 if self.pulse is None or self.alone else .92 if self.step == 1 else 1.08)
        return 1 if period >= limit else 2

    def _count(self, now, beat, before):
        """The beats the dance moves on: every one, or every second one of a fast song."""
        if self._lost(now, beat):
            while self.pulse.at < now:
                self.pulse, self.count = self.pulse._replace(at=self.pulse.at + self.pulse.period), self.count + 1
            return
        last, step = None if self.alone else self.pulse, self._steps(self.kind, beat.period)
        if beat.bar is not None and self.kind != "antenna_dance":  # a waltz goes from bar to bar
            step, beat = 3, beat._replace(at=beat.bar)
        other = step != self.step and 3 in (step, self.step)
        last = None if other else last
        period = step * beat.period
        if step == 3:
            since = 0
        elif last is not None:  # the same beats as before, as closely as they can be told
            since = round((beat.at - last.at) / beat.period) % step
        elif step == 2 and len(loud := beat.heard[-8:]) == 8:  # at half time, go with the louder half
            since = int(loud[0] + loud[4] < .85 * (loud[2] + loud[6]))
        else:
            since = 0
        at = beat.at - since * beat.period
        if last is not None:
            count = self.count + round((at - last.at) / last.period)
        elif before is None:
            count = 0
        else:  # it was swaying already, so take the side that comes next anyway
            count = round(before + (at - now) / period)
        if last is not None and step != self.step:  # the song is counted at half or twice the pace now, and she is as far into this phrase as she was
            self.first = count - 2 * round((count - self.first) * self.step / step / 2)
        self.pulse, self.count, self.step, self.alone = Beat(at, period), count, step, False
        if last is None:
            self.tried = 0
        else:
            self.tried += (at - last.at) / beat.period * (1 if beat.sure >= HARDLY[0] else HARDLY[1])
        self.soft = self.soft and beat.sure < SURE and self.tried < CAREFUL
        if self.soft or other or not self.danced:
            self.first, self.plan = count - count % 2, [] if other else self.plan[:1]  # a phrase begins on the left

    def _lost(self, now, beat):
        """Whether to go on as before, because the song seems to have gone over to another beat and that is not sure. In a break or a
        roll of the drums it has not."""
        if self.soft or self.alone or beat.sure >= DOUBT or beat.bar is not None:
            self.astray = None
            return False
        period, pace = self.pulse.period / self.step, beat.period
        off = (beat.at - self.pulse.at) / period
        if abs(pace / period - 1) < .05 and abs(off - round(off)) < .15:
            self.astray = None
            return False
        self.astray = now if self.astray is None else self.astray
        return now - self.astray < ASTRAY_S

    # What to do.

    def rows(self, times, size=1., early=0.):
        """(n, 9) offsets of the dance at these moments, at a size of 0 to 1. ``early`` is how much sooner the body has to be sent."""
        period = self.pulse.period
        beats, ears = (self.count + (times + early - sooner - self.pulse.at) / period for sooner in (SWING_EARLY_S, EARS_EARLY_S))
        size = size * (GROWS[1] + (1 - GROWS[1]) * min(1., self.danced / GROWS[0])) * np.interp(self.sure, (HARDLY[0], SURE), (MEEK, 1.))
        if self.soft:
            return self._fitted(Phrase(_which(SOFT)), beats, ears, size)
        length = self._length()
        at = (beats - self.first) / length
        burst = np.interp(beats, self.let_go + np.array([-1, 0, LET_GO, LET_GO + 1]), (1., BURST, BURST, 1.))[:, None] if self.let_go > 0 else np.ones((len(times), 1))
        edge = np.round(at)  # one move goes over into the next around the beat on which the phrase begins
        out = np.zeros((len(times), 9))
        for n in np.unique(edge).astype(int).tolist():
            now, k = edge == n, (max(0, n - 1), max(0, n))
            turns = self._phrase(k[0]).turned != self._phrase(k[1]).turned  # over to the other side takes a whole beat, or it would be a jerk
            u = np.clip((at[now] - n) * length * period / (max(OVER_S, period) if turns else OVER_S) + .5, 0., 1.)
            a, b = (self._danced(i, beats[now] - self.first, ears[now] - self.first, size * burst[now]) for i in k)
            out[now] = a + (u * u * (3 - 2 * u))[:, None] * (b - a)
        here, last = (np.array(FACES)[(edge - k).astype(int) % len(FACES)] for k in (0, 1))
        w = np.clip(2 * (at - edge) + .5, 0., 1.)
        out[:, [YAW, BODY]] += (last + w * w * (3 - 2 * w) * (here - last))[:, None] * size
        hit = HIT * size * np.maximum(0., 1 - abs(np.round((ears - self.first) / length) * length - (ears - self.first)) * period / .35)
        out[:, RIGHT], out[:, LEFT] = out[:, RIGHT] - hit, out[:, LEFT] + hit
        if self.tense > TENSE:
            out = HELD * out + LOW
            out[:, RIGHT], out[:, LEFT] = out[:, RIGHT] - 40., out[:, LEFT] + 40.
        return out

    def figure(self, now, kind):
        """(skill, words) of the move it does at this moment, or the first of this kind of dance before that has begun."""
        if self.pulse is None or not self.kind:
            return SAID[_which(DANCES[kind].phrases[0][0])]
        return SAID[_which(SOFT) if self.soft else self._phrase(self._at(now)).which]

    def _at(self, now):
        """Which phrase this is, since the first."""
        return max(0, math.floor((self.count + (now - self.pulse.at) / self.pulse.period - self.first) / self._length()))

    def _length(self):
        """How many beats of the dance one move lasts."""
        return PHRASE / self.step if self.step < 3 else 4

    def _phrase(self, n):
        while len(self.plan) <= n:
            self.plan.append(self._think_of(len(self.plan)))
        return self.plan[n]

    def _think_of(self, n):
        """The ``n``th phrase of this song: as wild as it is to be there, and something that has not been seen for a while."""
        there = DANCES[self.kind].phrases if self.step < 3 else WALTZES
        when = self.pulse.at + (self.first + n * self._length() - self.count) * self.pulse.period
        last = self.lately | {p.which: when for p in self.plan[-1:]}  # the one before may still be to come
        old = sorted(there, key=lambda m: last.get(_which(m[0]), -math.inf))
        fresh = [m for m in old if when - last.get(_which(m[0]), -math.inf) > AGAIN_S] or old[:max(1, len(old) // 2)]
        wild = RISES[n % len(RISES)]
        near = min(abs(w - wild) for _, w in fresh)
        likely = [m for m, w in fresh if abs(w - wild) == near]
        move = self.rng.choice(likely) if self.lately else likely[0]
        breaks = n > 0 and self.step < 3 and self.kind != "antenna_dance" and self.rng.random() < ENDS[n % len(RISES) != len(RISES) - 1]
        turned = self.rng.random() < TURNED
        if self.plan and self.plan[-1].ends:  # it goes on from the side on which it stood
            before, stood = self.plan[-1], self._length() - self._break(self.plan[-1])
            turned = before.turned != (math.cos(math.pi * stood * (.5 if MOVES[before.which].wide else 1)) < 0)
        return Phrase(_which(move), turned, self.rng.random() < SWAPPED, self.rng.choice(tuple(BREAKS)) if breaks else "")

    @staticmethod
    def _break(phrase):
        """Beats of the dance for which it stands still at the end. It stops where it turns back anyway, at one side or the other."""
        return max(BREAKS.get(phrase.ends, 0), 2 * MOVES[phrase.which].wide) if phrase.ends else 0

    def _danced(self, n, beats, ears, size):
        """The ``n``th phrase at these beats since the first."""
        phrase = self._phrase(n)
        stands = (n + 1) * self._length() - self._break(phrase)
        if phrase.ends == "pose":
            ears = np.minimum(ears, stands)
        out = self._fitted(phrase, np.minimum(beats, stands) if phrase.ends else beats, ears, size)
        if phrase.ends == "ears":
            solo = self._fitted(Phrase(_which(FLAP), phrase.turned), beats, ears, SOLO)
            out[:, EARS] += np.clip(2 * (beats - stands), 0., 1.)[:, None] * (solo - out)[:, EARS]
        return out

    def trick(self, now, ahead):
        """What she shows off with next, if a break begins between now and ``ahead`` seconds later, or None."""
        if self.pulse is None or self.soft or not self.kind or not self.danced:
            return None
        n = self._at(now)
        begins = self.pulse.at + (self.first + (n + 1) * self._length() - self._break(self._phrase(n)) - self.count) * self.pulse.period
        return (self.first, n) if self._phrase(n).ends and 0 <= begins - now < ahead else None

    def bounce(self, times, early=0.):
        """(n, 9) offsets that keep the beat while something else breaks into the dance."""
        if self.soft or not self.danced:
            return np.zeros((len(times), 9))
        beats = self.count + (times + early - SWING_EARLY_S - self.pulse.at) / self.pulse.period
        return self._fitted(Phrase(_which(BOUNCE)), beats, beats, 1.)

    def _fitted(self, phrase, beats, ears, size):
        """A move at this size, or on each axis as large as the body can make it at this pace."""
        phrase = phrase._replace(ends="")
        return np.minimum(size, _room(phrase, round(self.pulse.period, 2), self.step)) * _shape(phrase, beats, ears, self.step, self.pulse.period)
