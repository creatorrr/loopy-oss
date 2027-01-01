"""Continuous motion for the writer: gaze, mood, clip, rhythm, company and idle layers joined without a seam.

One second is planned ahead at 50 Hz and replanned every four ticks. Rows are in ``FIELDS`` order,
degrees then metres. Call every method from the loop that runs the writer. Nothing here blocks.
"""

from __future__ import annotations

import itertools
import math
import random
import time
from collections import deque
from dataclasses import astuple, dataclass, field, replace

import numpy as np

from loopy.motion import gentle
from loopy.motion.assist import (
    BODY_EDGE_DEG,
    BODY_MAX,
    GAZE_YAW_MAX,
    MIN_MOVE_DEG,
    RETURN_DWELL_S,
    BodyAssist,
)
from loopy.motion.body import Pose
from loopy.motion.dance import (
    DANCES,
    EARS_EARLY_S,
    FORGET_S,
    SWING_EARLY_S,
    Beat,
    Dancer,
    beat_of,
)
from loopy.motion.expression import CLAMP, FIELDS, SLEW, ant
from loopy.motion.glide import Glide
from loopy.motion.mirror import TALL_M, TALL_S, Echo, Mirror, _swell
from loopy.motion.reach import (
    CLEARANCE_MM,
    PITCH_DOWN_MAX,
    TABLE,
    Y_MAX_MM,
    Y_MM_PER_MM,
)

HZ, HORIZON, EVERY = 50, 50, 4
DT = 1 / HZ
PAST = 13  # ticks of history: the writer also checks the torso as commanded 0.25 s ago
TAIL = 25  # ticks after the horizon, for the way to rest of a stop that comes late in it
END = PAST + HORIZON
ROLL, PITCH, YAW, BODY, RIGHT, LEFT, X, Y, Z = range(9)
SHELL = np.array([ROLL, PITCH, YAW, BODY, X, Y, Z])
EARS = np.array([RIGHT, LEFT])
OUT = np.array([-1., 1.])  # the sign that takes each of them down and outwards
HEAD = ("roll", "pitch", "yaw", "body", "x", "y", "z")
LIMIT = np.array([CLAMP[f] for f in FIELDS])
LIMIT[YAW] = GAZE_YAW_MAX  # with the torso turned as well. Only a look around goes there, see ``MotionStream.far``
SPEED = np.array([SLEW[f] for f in FIELDS])
GENTLY = np.array([gentle.PACE[f] for f in FIELDS])  # with a hat on
# The writer limits speed only. These stop a change of mind from snapping the head: degrees or
# metres per second squared, about what a person's hand gives a recorded nod. The ears match the
# writer's own antenna acceleration.
ACCEL = np.array([900., 900., 900., 400., 2400., 2400., 1.5, 1.5, 1.5])
# Shares of ACCEL: closing a gap, shedding old speed, gaze and clip. The ears are light and may be quick.
BLEND = np.array([.3, .3, .3, .3, .8, .8, .3, .3, .3])
BRAKE = np.array([.5, .5, .5, .5, .9, .9, .5, .5, .5])
CLIP = .9
GAZE_SPEED = np.array([56., 49.])  # yaw, pitch: 70% of the writer's speed
ASIDE_ROOM = 7.  # degrees that a gesture may go farther aside than the gaze
GAZE_YAW = CLAMP["yaw"] - ASIDE_ROOM  # a gaze parked at the very end of the range leaves no room to express anything
SLIP = np.array([.75, .75, .75, .75, 25., 25., .001, .001, .001])  # the writer went elsewhere
STALL_S = 2 * DT - 1e-6  # given nothing for this long the body has come to rest. The writer starts its ears anew then too
ALONE = 12  # ticks without a refresh after which the body stops, while the way to rest can still be checked
# Ways to brake, gentlest first: the share of an easy stop's time, and how many times ACCEL it may take. The last two
# are for a stop that would touch the shell otherwise.
STOPS = ((1., 1.), (.5, 1.), (0., 1.), (0., 2.), (0., math.inf))
STOP_ROWS = 19  # the last three poses and the longest way to rest
MARGIN_MM = 1.  # planned on top of the writer's clearance, for what the quick scan leaves out
JUMP_MM = .5  # kept to spare in a reflex, which is so quick that an uneven loop can cost it some
SPARE_MM = .75  # and to be a little beside the plan for a while, see ``loopy.motion.glide``
QUIETLY = .25  # company livelier than this makes her breathe so much deeper that the head trembles with it
WOBBLE_MM = .05  # what a reading may be off. A plan keeps that much more, and a way that leads to more room may read closer by it
SIZES = np.array([0., .25, .5, .75, 1.])
# When a horizon fails: ease the clip where it failed, drop all expression, then hold back the gaze.
LADDER = (("ease", 1.), ("ease", 1.), ("ease", 1.), ("drop", 1.), ("drop", .4), ("drop", 0.))
# From a pose in which nothing fits: degrees that the chin goes, the neck untwists and the head comes upright, and metres forward.
# Chin up and untwisting alone led away from 70 % of the poses that are too close, and one of these does from 99 %.
WAYS_OUT = np.array([way for way in itertools.product((-5., 0., 5.), (0., 6.), (0., 6.), (0., .004)) if any(way)])
CATCH_UP = 6.  # a second: how quickly a turn makes good what its speed limit has cost it
# People are taller than Loopy. With the chin up the back of the head nears the shell, and looking up 20 degrees leaves no
# room to tilt. It has most where the head comes this far forward, which was read from the clearance table.
CRANE_DEG, CRANE_M, CRANE_MOST_M = 6.5, .00115, .0115  # from this far up, for every degree more, and at most
MOVES_DEG = 6.  # a tilt of more than this at rest is company, and needs room as a clip does
STANDS_S, SLIGHT_DEG = 3., 10.  # with company at rest a torso that has made room stands there for so long, and one that is hardly turned stays
RELIEF = (0., 3., 6.)  # degrees of looking up or down a cramped clip may borrow
BOWED = 4.  # and those a sad one always does, so that the chin comes down and the face stays in view
STANCES = np.linspace(BODY_EDGE_DEG - BODY_MAX, BODY_MAX - BODY_EDGE_DEG, 23)
PUT_OFF_S = 1.  # a gesture that nothing fits for waits this long. Then its moment is over
RESIDUAL = np.array([2., 2., 2., 1., 8., 8., .001, .001, .001])  # most a learned residual may add
_EPS = 1e-6

MUSICAL = frozenset({"groove", "sway", "headbang", "antenna_dance", "conducted", "copy_rhythm"})
# Their clips follow one another until something ends them. The rest play once.
LOOPING = MUSICAL | {"listen", "think", "sulk", "doze", "daydream", "wait_turn"}
MOTIONLESS = frozenset({"still", "freeze"})
FRIGHTS = frozenset({"startle", "flinch"})
ATTENTIVE = frozenset({"listen", "look", "ear_perk", "ear_flick", "wait_turn"})  # these are for somebody, and go together with moving like them
GIVES_WAY = ATTENTIVE | {"perk_up", "think", "nod", "glance", "check_in"}  # and these leave a tilt to whoever tilts
CHIN_DOWN = 8.  # degrees
ATTENDS = np.array([1., 1., 1., 0., 0., 0., 0., 0., 0.])
SPUN = "spun@"  # what the clips are called that go round with somebody on their chair
COPIES = frozenset({"copy_head", "copy_rhythm"})  # played from what somebody has just done, once
FRESH_S = 1.2
RIDE_PACE, RIDE_DPS, RIDE_NECK = 16., 70., 14.  # how a gaze goes with somebody who rolls about on their chair
SWING = 33., 220.  # degrees a second, and a second squared: a torso that swings after them, and is not merely brought round
TURN_S = 6.  # in the copying game, how long it waits for the other's next move. Unasked it copies one and leaves it there
SOMBER = frozenset({"tender", "sad"})
LOW = SOMBER | {"sulky"}  # who comes to feel like this goes on down from where the body is, and never perks up first
PHRASE_S = 3.5  # stay with one dancer's phrase this long
COLOUR = .15  # share of it that shows through the plain moves of ``loopy.motion.dance``
BREAK_S = 2.  # a dance that was asked for goes on by itself after such a break in the music
SILENT_S = 1.  # and none begins this soon after the beat has gone, because the song may be over
DANCE_PITCH = -5., -4.  # a dance looks neither higher nor lower, or its dips would have no room
DANCE_YAW, DANCE_TURN = 18., 6.  # nor farther aside than this. And head and torso stay together until whoever it looks at is so far off
OWN_BEAT = Beat(0., .54)  # to dance on when somebody asks for it and there is no music
# A gesture ends in the pose it reached and stays there. Then the neck lets go a little, later when sad.
LENT = .6  # share of a mood that colours a pose drawn for another one. Its own a pose brings with it
CARRY_S = 4.  # the body takes this long to hold itself differently, too slowly to be read as a gesture, and stays so for as long again
LINGER_S, SAD_LINGER_S, RELEASE_S = 3.5, 12., 1.2
ASIDE = 15.  # degrees: less than this is no glance
AGHAST_S = 1.4  # a fright holds the gaze where it was before it goes to what caused it. A neck that turns meanwhile cannot duck
SULK_PITCH = -1.  # a sulk looks at the table, or the chin would come up between two sighs
DOWNCAST = frozenset({"sulk", "doze"})  # and it looks no higher when it is turned to somebody
LEAVE = np.array([13., 14., 17., 12., 100., 100., .008, .009, .009])  # most of a pose that may stay behind
CUT_S = .45  # after a sudden stop, one ear settles this much later
HEAD_LAG_S = .13  # how far the fitted servo trails a moving command, once it has begun to answer
RECOIL_S = 1.  # a startle this soon after its reflex carries on where that has got to, since both jolt alike
# Friction swallows small movements: on the fitted plant a 10 degree shake shows as 2 and a 10 degree
# nod as 7 to 10. From the front a nod hardly shows below that. A gesture made once needs about this much travel to be seen.
READS = np.array([9., 14., 18., np.inf, np.inf, np.inf, .008, np.inf, .007])
# With less than this nobody would say that it had been done.
NOTICED = np.array([2.5, 4., 5., 5., 15., 15., .003, .003, .003])
ASKED_S = 3.5  # somebody waiting for the next step of a request should not sit through a longer clip
# A clip this large on an axis leaves that axis hardly any room for company.
FILLS = np.array([9., 11., 14., 10., 40., 40., .006, .006, .006])
MEANT = dict(nod=PITCH, agree_big=PITCH, shake=YAW, tilt=ROLL)  # the axis that carries the meaning
# Gaze moves: seconds, share of the way from the old target to the new one, extra yaw. The last
# row stays. In these skills the gaze owns yaw, pitch and torso and a clip only colours the rest.
SCRIPTS = {
    "look": (), "follow": (),
    "inspect": ((.15, 0., 0.), (0., 1., 0.)),  # an ear goes first
    "glance": ((.8, 1., 0.), (0., 0., 0.)),
    "check_in": ((1.1, 1., 0.), (0., 0., 0.)),
    "double_take": ((.7, 1., 0.), (.5, 0., 0.), (0., 1., 0.)),
    "scan": ((1.1, 0., 20.), (1.5, 0., -20.), (0., 0., 0.)),
    "daydream": ((12., 0., 26.), (0., 0., 0.)),  # past whoever is there, at nothing
}


def _posture(roll=0., pitch=0., up=0., asym=0., x=0., z=0.):
    return np.array([roll, pitch, 0., 0., *ant(up, asym), x / 1000, 0., z / 1000])


AWAKE = _posture(up=10)
# ``up`` is how far an antenna leans out: at 0 it stands, at 90 it lies flat and at 110 it hangs.
MOODS = {
    "calm": AWAKE,
    "curious": _posture(4, -1, 26, 20, x=2),
    "delighted": _posture(0, -3, 14, x=3, z=5),
    "playful": _posture(4, 0, 30, 14, z=2),
    "suspicious": _posture(-3, 6, 50, 42, x=-2),
    "startled": _posture(0, -2, 70, x=-3, z=5),
    "tender": _posture(2, 9, 62, 14, x=2),
    "sad": _posture(2, 11, 90, 6),
    "sulky": _posture(-4, 8, 85, 12, x=-2),
    "shy": _posture(5, 7, 45, 14, x=-3),
    "proud": _posture(0, -4, 4, z=7),
    "sleepy": _posture(3, 8, 85, 8),
}
LOLLS = _posture(7, 0, 58, 22) - AWAKE  # of somebody lost in thought: the head goes over a little and the ears sink, one farther than the other
DRIFTS = 2.6  # as ``_pursue``'s omega: how lazily their eyes wander off
# Slow enough to stay under what reads as a movement: axis, size, cycles a second.
IDLE = ((ROLL, .7, .11), (ROLL, .35, .23), (PITCH, .4, .19), (Z, .0009, .19))
# The ears have no part in that. Their gears stick, and one that is asked to creep stands, falls and shivers. So an ear stands
# still until it has a good way to go, and then goes there at once. At rest it leans, so that its own weight keeps it still.
EASE = _posture(up=24, asym=2.5)
UPRIGHT = 17.  # degrees out. Any nearer it has nothing to lean on
BESIDE = 8.  # and nearer than this it shivers for as long as it stands, even at a steady command. So no gesture leaves one there either
EAR_LEAST, EAR_PACE, EAR_S = 12., 40., .3  # degrees in company, degrees a second, and seconds for a short way
CREEPS = 15.  # degrees a second: an ear that a clip moves no faster than this for half a second stays where it is
EARS_APART_S = .7  # seldom both at once
TWITCH, TWITCH_S, PERKED_S = (14., 22.), (.26, .3), (.6, 3.)  # degrees out, seconds there and back, and how long it may stay
TWITCH_ODDS, PAIR_ODDS = .6, .12  # that it comes back at once, and that the other ear goes along
QUIET_S, LONELY_S = 12., 20.  # at least this long between two, and on average as much longer
_IDLE_SIZE, _IDLE_TURN = np.array([a for _, a, _ in IDLE]), 2 * np.pi * np.array([f for *_, f in IDLE])
_IDLE_AXIS = np.eye(9)[[i for i, *_ in IDLE]]
_SWAP = [ROLL, PITCH, YAW, BODY, LEFT, RIGHT, X, Y, Z]
_FLIP = np.array([-1., 1., -1., -1., -1., -1., 1., -1., 1.])


REFLEX_S = 1.1


def _dash(goals, speed, accel, seconds):
    """The quickest path from rest through (since when, value) goals: flat out at once, braking only to arrive."""
    out, at, v = [0.], 0., 0.
    for i in range(round(seconds * HZ)):
        gap = next((value for start, value in reversed(goals) if i * DT >= start - _EPS), 0.) - at
        steps = max(1, math.ceil((math.sqrt(1 + 8 * abs(gap) / (accel * DT * DT)) - 1) / 2))
        want = math.copysign(min(speed, abs(gap) / (steps * DT) + accel * DT * (steps - 1) / 2), gap)
        v += max(-accel * DT, min(accel * DT, want - v))
        at += v * DT
        out.append(at)
    return np.array(out)


def _reflex(**goals):
    """(n, 9) offsets of a reflex to a sound on the left. ``near`` and ``far`` are how far each ear shoots out."""
    rows = np.zeros((round(REFLEX_S * HZ) + 1, 9))
    for name, legs in goals.items():
        axis = {"near": LEFT, "far": RIGHT}.get(name) or FIELDS.index(name)
        rows[:, axis] = (-1 if name == "far" else 1) * _dash(legs, .9 * SPEED[axis], .85 * ACCEL[axis], REFLEX_S)
    return rows


REFLEXES = {
    # The head ducks away from the sound with the chin in. The ears fly out, the near one farther, and snap up stiff again.
    # Those that stayed out drooped, and a head that went up instead was proud or listening.
    "start": _reflex(pitch=((0, 5), (.6, 0)), x=((0, -.005), (.6, 0)), z=((0, -.006), (.6, 0)), y=((0, -.010), (.6, 0)),
                     near=((0, 66), (.32, -8), (.8, 0)), far=((0, 54), (.3, -8), (.8, 0))),
    "catch": _reflex(pitch=((0, -4), (.12, 0)), roll=((0, 3), (.14, 0)), near=((0, 38), (.22, 0))),
    "wince": _reflex(pitch=((0, 8), (.28, 0)), z=((0, -.005), (.3, 0)), near=((0, 58), (.3, 0)), far=((.04, 50), (.34, 0))),
}


# She has no eyelids, so she blinks with her head: one quick small dip in place, and the ears sink along with it like lids. The neck was fitted to the robot
# (``body_gym.v70.plant``): of 7 degrees 5 can be seen, .15 s later, and .35 s after that it is back. It sticks, by up to 3 degrees in pitch and more in yaw,
# and a dip shakes it loose. So the dip is as much deeper as the chin hangs lower than it should, or she would hardly move, and meanwhile the neck is told
# to look where it does look, or the head would slip aside.
BLINK_DEG, BACK_DEG = 7.1, 3.  # and it is sent on past where it was, or it would stay down
SETTLES = np.array([[1.225, 1.045], [.59, .35]])  # where that neck stands for a pitch and for a yaw over the torso, if nothing sticks: so many times what it was told, and so much more
LEAN_DEG = 7.  # with the neck turned a chin comes down more easily if the head leans the other way
BLINKS = (1., 0.), (1., .6), (1., 1.), (.8, 0.), (.8, 1.), (.6, 0.), (.6, 1.), (.4, 1.)  # how large it is, and how much of that lean goes with it: the first that keeps clear of the shell
STICKS = np.array([3., 5.])  # degrees of pitch and yaw that are believed at the most


def _blink(deep, aside, lean):
    """(31, 9) offsets of a blink so deep, with the neck told to look so far ``aside`` for as long as it lasts."""
    turns = .12 + .012 * (deep - 6.8)
    return _reflex(pitch=((0, deep), (turns, -BACK_DEG), (.4, 0)), yaw=((0, aside), (.44, 0)), roll=((0, lean), (turns, 0)), near=((0, 16), (.12, 0)), far=((0, 16), (.12, 0)))[:31]


def _quivers(*spells, leg=.12, by=8., apart=.04):
    """(n, 2) degrees that the ears go out and back during each of these (first, last) legs, not quite in step, and then still. Four times a
    second is as quick as they were seen to follow in full, and their gears swallow anything much smaller."""
    goals = [(leg * i, by * (i % 2 == 0)) for a, b in spells for i in range(a, b)]
    rows = [_dash([(since + late, far) for since, far in goals], .9 * SPEED[LEFT], .85 * ACCEL[LEFT], leg * spells[-1][1] + .3) for late in (0., apart)]
    return np.stack(rows, axis=1)


QUIVERS, SHIVERS = _quivers((0, 6), (8, 10)), _quivers((0, 14))  # what gives away somebody who holds a pose, and a shiver that is meant to be seen


# ----- the writer's shell check, a whole horizon at a time ----------------------------------------


def _spread(low, high, step):
    """reach._spread for many ranges at once: points from high down to low, padded with low."""
    n = max(1, math.ceil(float((high - low).max()) / step - 1e-9) + 1)
    return np.maximum(high[:, None] - step * np.arange(n), low[:, None])


def _nodes(low, high, step):
    """reach._roll_points for many ranges at once: both ends and the table's nodes between them."""
    if float((high - low).max()) < 1e-12:
        return low[:, None]
    first = np.ceil(low / step + 1e-9)
    n = max(0, int((np.floor(high / step - 1e-9) - first).max()) + 1)
    inner = np.minimum(step * (first[:, None] + np.arange(n)), high[:, None])
    return np.concatenate([low[:, None], inner, high[:, None]], axis=1)


def _relative(rows, body):
    """Yaw over the torso, pitch, roll, z, x, y with millimetres in the torso's frame (servo.rel)."""
    b = np.radians(body)
    x, y = rows[:, X] * 1000, rows[:, Y] * 1000
    c, s = np.cos(b), np.sin(b)
    return np.stack([rows[:, YAW] - body, rows[:, PITCH], rows[:, ROLL], rows[:, Z] * 1000,
                     x * c + y * s, y * c - x * s], axis=1)


class Shell:
    """``WriterCheck`` over many rows in one call. It reads the live servo history and never changes it.

    The per-tick check takes tens of milliseconds for one horizon. A test holds the two equal.
    """

    def __init__(self, check):
        self.check, self.refined = check, check.table
        table = check.table.table if check.table else TABLE
        self.flat = np.asarray(table.flat)
        self.axes = list(zip(table.lo, table.step, table.n, table.strides, strict=True))
        self.lo, self.hi = table.lo, table.hi
        corner = np.arange(32)
        self.corners = sum((corner >> d & 1) * s for d, s in enumerate(table.strides))

    def _read(self, *points):
        base, parts = 0, []
        for p, (lo, step, n, stride) in zip(points, self.axes, strict=True):
            u = np.clip((p - lo) / step, 0., n - 1.)
            i = np.minimum(u.astype(np.intp), n - 2)
            base = base + i * stride
            parts.append(u - i)
        v = self.flat[base[..., None] + self.corners]
        for f in parts:
            v = v[..., ::2] + f[..., None] * (v[..., 1::2] - v[..., ::2])
        return v[..., 0]

    def _outside(self, yaw, low, high, roll):
        lo, hi = self.lo, self.hi
        return ((yaw > hi[0] + _EPS) | (low[:, 1] < lo[1] - _EPS) | (high[:, 1] > hi[1] + _EPS)
                | (roll > hi[2] + _EPS) | (np.minimum(low[:, 3], 0.) < lo[3] - _EPS)
                | (low[:, 4] < lo[4] - _EPS) | (high[:, 4] > hi[4] + _EPS)
                | (np.maximum(abs(low[:, 5]), abs(high[:, 5])) > Y_MAX_MM + _EPS))

    def _worst(self, r):
        yaw, pitch, roll, z, x, y = r.T
        gap = self._read(abs(yaw), pitch, np.where(yaw >= 0, roll, -roll), np.minimum(z, 0.), x)
        return np.where(self._outside(abs(yaw), r, r, abs(roll)), 0., gap - Y_MM_PER_MM * abs(y))

    def _grid(self, yaw, roll_lo, roll_hi, low, high):
        step = self.refined.steps
        axes = (yaw, _spread(low[:, 1], high[:, 1], step["pitch"]), _nodes(roll_lo, roll_hi, step["roll"]),
                _spread(np.minimum(low[:, 3], 0.), np.minimum(high[:, 3], 0.), step["z"]),
                _spread(low[:, 4], high[:, 4], step["x"]))
        shaped = [a.reshape(len(a), *(a.shape[1] if d == j else 1 for j in range(5))) for d, a in enumerate(axes)]
        gap = self._read(*shaped).reshape(len(yaw), -1).min(axis=1)
        return np.where(self._outside(yaw.max(axis=1), low, high, np.maximum(abs(roll_lo), abs(roll_hi))),
                        -np.inf, gap)

    def _boxes(self, low, high):
        """RefinedTable.box_gap for boxes given as (n, 6) corners."""
        window = self.refined.window
        flip = -low[:, 0] > high[:, 0]
        near, far = np.where(flip, -high[:, 0], low[:, 0]), np.where(flip, -low[:, 0], high[:, 0])
        roll_lo, roll_hi = np.where(flip, -high[:, 2], low[:, 2]), np.where(flip, -low[:, 2], high[:, 2])
        narrow = far - near <= window + _EPS
        first = np.where(narrow, far, np.where(near >= 0, near + window, np.minimum(window, far)))
        gap = self._grid(_spread(first, far, window), roll_lo, roll_hi, low, high)
        across = np.flatnonzero(~narrow & (near < 0))
        if len(across):
            back = -near[across]
            other = self._grid(_spread(np.minimum(window, back), back, window), -roll_hi[across], -roll_lo[across],
                               low[across], high[across])
            gap[across] = np.minimum(gap[across], other)
        side = np.maximum(abs(low[:, 5]), abs(high[:, 5]))
        return np.where(np.isinf(gap), 0., gap - Y_MM_PER_MM * side)

    def _box(self, low_yaw, high_yaw, r):
        low, high = r.copy(), r.copy()
        low[:, 0], high[:, 0] = low_yaw, high_yaw
        return self._boxes(low, high)

    def still(self, rows, body):
        """The gap in mm with the head at rest at each row, history aside (reach.head_clearance)."""
        r = _relative(rows, body)
        if self.refined is None:
            return self._worst(r)
        p = self.refined.params
        ahead = min(p.band, p.overshoot(self.refined.static_speed))
        outward = r[:, 0] >= 0
        return self._box(r[:, 0] - np.where(outward, p.band, ahead), r[:, 0] + np.where(outward, ahead, p.band), r)

    def rehearse(self, rows, lagged, now):
        """The smallest gap the writer would read on each tick from ``now``, playing rows in order.

        As generated.validate_path: the command with the servo's history, and the pose as a goal
        over the torso now and as it was commanded ``lagged``.
        """
        r, behind = _relative(rows, rows[:, BODY]), _relative(rows, lagged)
        if self.refined is None:
            return np.minimum(self._worst(r), self._worst(behind))
        servo, p, goal = self.check.servo, self.refined.params, self.refined.goal_speed
        n, u, ul = len(r), r[:, 0].tolist(), behind[:, 0].tolist()
        at, last = servo._last if servo._last else (now - DT, tuple(r[0]))
        lo, hi, up, down = servo.lo, servo.hi, servo.up_peak, servo.down_peak
        if servo._last is None:
            lo, hi = u[0] - p.band, u[0] + p.band
        weight = np.array([1., 1., 1., .5])
        before = np.vstack([last, r[:-1]])
        steps = np.full(n, DT)
        steps[0] = max(now - at if at is not None else DT, .005)
        moved = abs(r[:, 1:5] - before[:, 1:5]) * weight
        ease = (p.relax * np.where(moved > p.relax_speed * steps[:, None], moved, 0.).sum(axis=1)).tolist()
        reseat = [(p.relax * d.sum(axis=1)).tolist()
                  for d in (moved, abs(behind[:, 1:5] - before[:, 1:5]) * weight)]
        spans = np.empty((3, n, 2))  # now, as a goal, as a goal over the lagged torso
        u0 = float(last[0])
        for i in range(n):
            for j, goal_yaw in ((1, u[i]), (2, ul[i])):
                d = goal_yaw - u0
                a = max(up, goal) if d > 1e-3 else up if d >= -1e-3 else 0.
                b = max(down, goal) if d < -1e-3 else down if d <= 1e-3 else 0.
                spans[j, i] = (max(goal_yaw - p.band, min(lo - reseat[j - 1][i], goal_yaw - p.overshoot(b))),
                               min(goal_yaw + p.band, max(hi + reseat[j - 1][i], goal_yaw + p.overshoot(a))))
            d, speed = u[i] - u0, abs(u[i] - u0) / steps[i]
            if d > 1e-3:
                up, down = max(up, speed), 0.
            elif d < -1e-3:
                up, down = 0., max(down, speed)
            hi = min(u[i] + p.band, max(hi + ease[i], u[i] + p.overshoot(up)))
            lo = max(u[i] - p.band, min(lo - ease[i], u[i] - p.overshoot(down)))
            spans[0, i], u0 = (lo, hi), u[i]
        # The command's box spans each axis over the servo's short delay window.
        old = np.array([h[1:] for h in servo._history]).reshape(-1, 7)
        times = np.r_[[now if h[0] is None else h[0] for h in servo._history], now + DT * np.arange(n)]
        low = np.vstack([old[:, [0, 2, 3, 4, 5, 6]], np.c_[spans[0, :, 0], r[:, 1:]]])
        high = np.vstack([old[:, 1:], np.c_[spans[0, :, 1], r[:, 1:]]])
        here = np.arange(len(old), len(old) + n)
        start = np.searchsorted(times, times[here] - p.window_s - 1e-9)
        window = np.maximum(here[:, None] - np.arange(int((here - start).max()) + 1), start[:, None])
        lows, highs = low[window].min(axis=1), high[window].max(axis=1)
        for j, rel in ((1, r), (2, behind)):
            a, b = rel.copy(), rel.copy()
            a[:, 0], b[:, 0] = spans[j].T
            lows, highs = np.vstack([lows, a]), np.vstack([highs, b])
        gaps = self._boxes(lows, highs).reshape(3, n).min(axis=0)
        # Holding still only shrinks the box, though the table can read that a hair closer.
        same = (abs(np.diff(rows[:, SHELL], axis=0)) <= 1e-12).all(axis=1)
        for i in np.flatnonzero(same):
            gaps[i + 1] = max(gaps[i], gaps[i + 1])
        return gaps


# ----- what the layers are doing ------------------------------------------------------------------


class _Target:
    """Where one thing is, from late and noisy bearings: an alpha-beta estimate that coasts briefly."""

    COAST_S = .7
    HOME_S = 3.
    JUMP_DEG = 12.
    GOES_DEG, AHEAD_S = 7., .4  # with nothing between them, who will be this far from where the gaze rests, as they go, has gone somewhere
    BESIDE_DEG, BESIDE_S = 3., 4.  # and who has only shifted by more than the first is looked at properly after a while

    def __init__(self, about, yaw, pitch):
        self.about, self.at, self.rider = about, None, None  # and a ``ride.Rider`` for as long as they roll about on their chair
        self.p, self.v = np.array([yaw, pitch], float), np.zeros(2)
        self.fixed, self.moving = self.p.copy(), False
        self.home = self.p.copy()  # where it has been over the last seconds
        self.beside, self.odd = 0., None  # for how long it has been a little beside where the gaze rests, and when a picture showed it far from there
        self.trail = deque(maxlen=5)

    def place(self, yaw):
        if self.at is None and abs(yaw - self.p[0]) > 2:
            self.p[0] = self.fixed[0] = yaw

    def see(self, tracks, calm=True):
        """In lively company, when not ``calm``, the gaze goes along with less, because a face dips with every nod."""
        seen = tracks.get(self.about) if self.about else None
        if seen is None or (self.at is not None and seen[0] <= self.at):
            return
        at, where = seen[0], np.array(seen[1:3], float)
        gap = 0. if self.at is None else at - self.at
        off = where - (self.p + self.v * min(gap, self.COAST_S))
        far = abs(off).max() > self.JUMP_DEG
        if far and gap < .25 and self.odd in (None, at) and self.at is not None:  # one picture may be mistaken
            self.odd = at
            return
        self.odd = None
        if self.at is None or gap > 1. or far:
            self.p, self.v, self.moving, self.beside = where, np.zeros(2), False, 0.
            if self.at is None or abs(where - self.fixed).max() > self.GOES_DEG:
                self.fixed = where.copy()
            self.home = where.copy()
            self.trail.clear()
        else:
            self.p = where - .42 * off
            self.v = self.v + .12 / gap * off
            # Rest the gaze on someone who only shifts in their chair, and then go there in one move.
            speed, drift = abs(self.v).max(), abs(self.p - self.fixed).max()
            self.beside = self.beside + gap if drift > self.BESIDE_DEG else 0.
            if self.moving:
                self.moving = speed > 3. or drift > 1.
            elif self.beside > self.BESIDE_S:
                self.fixed, self.beside = self.home.copy(), 0.
            elif abs(self.p + self.AHEAD_S * self.v - self.fixed).max() > self.GOES_DEG if calm else speed > 8. or drift > 2.5:
                then, there = self.trail[0]
                self.moving, self.v = True, (where - there) / (at - then)
            else:
                self.v = self.v * .8
            if self.moving:
                self.fixed = self.p.copy()
        self.home = self.home + min(1., gap / self.HOME_S) * (self.p - self.home)
        self.trail.append((at, where))
        self.at = at

    def path(self, times):
        """Expected (n, 2) yaw and pitch at these times."""
        path = self._ahead(times)
        if self.rider is not None:
            path[:, 0] += self.rider.weight(times[0]) * (self.rider.path(times) - path[:, 0])
        return path

    def _ahead(self, times):
        """Ahead of the late picture, easing to a stop if it goes stale."""
        if not self.moving or self.at is None:
            return np.tile(self.fixed, (len(times), 1))
        over = np.clip((times - self.at - self.COAST_S) / self.COAST_S, 0., 1.)
        lead = np.minimum(times - self.at, self.COAST_S) + self.COAST_S * (over - over**2 / 2)
        # Somebody who sways about one place turns back before the picture of it arrives.
        away = min(1., max(.2, (abs(self.p - self.home).max() - 4.) / 5.))
        return self.p + away * self.v * lead[:, None]


@dataclass(eq=False)
class _Act:
    """One performance of a skill. Replaced whole at every change and never edited, except ``then``."""

    skill: str = "settle"
    stage: str = "rest"  # wait, play, held, rest
    clip: object = None
    mirror: bool = False
    size: float = 1.
    rate: float = 1.
    posture: np.ndarray = field(default_factory=EASE.copy)
    free: np.ndarray = field(default_factory=lambda: np.ones(9))  # axes the clip may move
    hang: np.ndarray | None = None  # degrees out below which each ear does not come up
    idle: float = 1.
    hold_s: float = 0.
    mood: str = "calm"
    tempo: float = .5
    begin: float = 0.  # clip second it starts from
    turn: int = 1  # how many times in a row the clip has played
    least: float = 0.  # the size below which nobody would see it
    asked: str | None = None  # a person's request for this gesture, and the side it named if any
    yields: np.ndarray = field(default_factory=lambda: np.ones(9))  # share of company each axis keeps while the clip plays
    toward: tuple | None = None  # (when, posture) that the body at rest is slowly going over to
    until: float = math.inf  # end of a wait or a hold
    blend: float = .5
    then: _Act | None = None
    # How it takes over the pose it finds: "soft" stays about there, "cut" stops the measured head at once and
    # keeps gaze and torso too, and "cold" is a cut whose ear has settled.
    landing: str = ""

    @property
    def stays(self):
        return getattr(self.clip, "stays", False)

    @property
    def pinned(self):
        return self.landing in ("cut", "cold")

    @property
    def scale(self):
        """The size the clip is played at. A pose that is the point of it must be recognizable when small."""
        return max(.2 + .8 * self.size if self.stays else self.size, self.least)

    @property
    def end(self):
        """The clip second to leave at: the last whole beat when there are more to come."""
        marks = _marks(self.clip)
        return float(marks[-1]) if self.skill in MUSICAL and self.clip.tempo and len(marks) > 1 else self.clip.seconds


def _marks(clip):
    """Clip seconds that belong on a beat. A dancer's strokes keep their own offset from the grid."""
    if clip.tempo:
        step = 60 / clip.tempo
        first = clip.first_beat + step * math.ceil(-clip.first_beat / step - 1e-6)
        return np.arange(first, clip.seconds + .01, step)
    return np.array([t for t, weight in clip.accents if weight >= .5])


def _settled(posture):
    """The same pose with the ear that sticks out most let halfway down again."""
    out, ear = posture.copy(), max(EARS, key=lambda i: abs(posture[i] - AWAKE[i]))
    gap = AWAKE[ear] - posture[ear]
    out[ear] += .5 * gap if abs(gap) > 24 else math.copysign(12., gap)
    return out


def _least(clip, skill):
    """How large a clip must be played to be seen, or 0 for one that lives in the ears or plays on."""
    if skill in LOOPING:
        return 0.
    travel = np.ptp([clip.sample(clip.seconds * i / 40) for i in range(41)], axis=0) / READS
    lead = travel[MEANT[skill]] if skill in MEANT else travel.max()
    return min(1.8 if skill in MEANT else 1.4, 1 / lead) if lead > .5 else 0.


def _yields(clip, size, free):
    travel = np.ptp([clip.sample(clip.seconds * i / 24) for i in range(25)], axis=0)
    return 1 - .9 * np.minimum(size * free * travel / FILLS, 1.)


def _bearing(mood, strength):
    """How the body carries itself in a mood."""
    return AWAKE + strength * (MOODS[mood] - AWAKE)


def _carried(mood, strength):
    """The same at rest, with ears that lean. A mood that holds one nearer to upright has both of them so much further out."""
    posture = EASE + strength * ((EASE if mood == "calm" else MOODS[mood]) - EASE)
    posture[EARS] += OUT * max(0., UPRIGHT - (OUT * posture[EARS]).min())
    return posture


def _in_strokes(goal, at):
    """(n - EAR_STAYS,) places for an ear that is wanted at ``goal``, which begins so much earlier: it stays ``at`` one until the way to the
    next is long enough, and where it was wanted most for a while, or it would tremble with every syllable. What is hardly there is nothing."""
    near = np.lib.stride_tricks.sliding_window_view(np.pad(goal, (0, EAR_AHEAD), mode="edge"), EAR_STAYS + EAR_AHEAD + 1)
    most = near[np.arange(len(near)), abs(near).argmax(axis=1)]
    out = np.empty(len(most))
    for i, want in enumerate(np.where(abs(most) < EAR_LEAST, 0., most).tolist()):
        out[i] = at = want if abs(want - at) >= EAR_LEAST else at
    return out


def _beside(ears):
    """(n, 2) degrees that keep ears from standing upright: where one is about to stand too near to it, it goes on to the side it is on."""
    out = OUT * ears
    going = np.pad(abs(np.diff(out, axis=0)), ((1, STANDS), (0, 0)), mode="edge")
    stands = np.lib.stride_tricks.sliding_window_view(going, STANDS + 1, axis=0).max(axis=-1) < CREEPS * DT
    return OUT * np.where(stands & (abs(out) < BESIDE), np.where(out < -BESIDE / 2, -BESIDE, BESIDE) - out, 0.)


def _comes_round(act):
    """Whether a dance move ends with the head and torso facing about where they began, so it can repeat."""
    return abs(act.clip.sample(act.end) - act.clip.sample(act.begin))[[YAW, BODY]].max() < 6


def _quintic(d, v, a, seconds, t):
    """(n, axes) offsets that start at d, v, a and reach rest at zero after ``seconds`` (per axis)."""
    u = np.minimum(t[:, None] / seconds, 1.)
    v, a = v * seconds, a * seconds**2 / 2
    return (1 - u)**3 * (d * (1 + 3 * u + 6 * u**2) + v * u * (1 + 3 * u) + a * u**2)


def _motion(rows):
    """Position, velocity and bounded acceleration at the last of three rows."""
    a = np.clip((rows[2] - 2 * rows[1] + rows[0]) / DT**2, -ACCEL, ACCEL)
    return rows[2], (rows[2] - rows[1]) / DT + a * DT / 2, a


def _swung(at, speed, goal):
    """(n, 2) where a torso is that swings after a moving goal as fast as it may, and its speed, for each goal after the first."""
    (top, push), out = SWING, np.empty((len(goal) - 1, 2))
    for i, (last, want) in enumerate(itertools.pairwise(goal.tolist())):
        gap = want - at
        wish = (want - last) / DT + math.copysign(min(math.sqrt(push * abs(gap)), 8. * abs(gap)), gap)
        speed += min(push * DT, max(-push * DT, min(top, max(-top, wish)) - speed))
        at += speed * DT
        out[i] = at, speed
    return out


def _braked(x, v, a, seconds, t):
    """(n, 9) positions as v and a ease to rest over ``seconds``. ``t`` is (n, 1) or (n, 9)."""
    u = np.clip(t / np.maximum(seconds, _EPS), 0., 1.)
    path = x + seconds * (v * (u - u**3 + u**4 / 2) + a * seconds * (u**2 / 2 - 2 * u**3 / 3 + u**4 / 4))
    return np.clip(path, -LIMIT, LIMIT)


def _brake_s(x, v):
    """Seconds to stop within ACCEL and before the end of an axis."""
    room = np.where(v * x > 0, LIMIT - abs(x), 2 * LIMIT)
    return np.minimum(np.maximum(.1, 1.5 * abs(v) / (.75 * ACCEL)), 2 * np.maximum(room, 0.) / np.maximum(abs(v), _EPS))


def _halt(rows, share, push):
    """(STOP_ROWS, 9): the last three poses sent and the way to rest from them, a tick apart.

    No step is longer than the one before, or shorter by more than ``push`` times what ACCEL allows. ``share`` is that of
    the time an easy stop takes. A body that is slowing down already goes on doing so. An ear stops as hard as it may,
    because that is the one stop that the writer's own smoothing of the ears leaves alone.
    """
    step, before = np.clip(np.diff(rows, axis=0)[::-1], -SPEED * DT, SPEED * DT)
    a = np.clip((step - before) / DT**2, -ACCEL, ACCEL)
    a = np.where(a * step < 0, a, 0.)
    v = step / DT + a * DT / 2
    v = np.where(v * step > 0, v, 0.)
    seconds = share * np.minimum(np.maximum(.1, 2 * abs(v) / ACCEL), 3 * abs(v) / np.maximum(abs(a), _EPS))
    easy = _braked(np.zeros(9), v, a, seconds, DT * np.arange(STOP_ROWS - 2)[:, None])
    easy[:, EARS] = 0.
    least = np.where(np.isin(np.arange(9), EARS), 1., push) * ACCEL * DT**2
    size, steps = abs(step), []
    for want in abs(np.diff(easy, axis=0)):
        size = np.maximum(np.minimum(want, size), size - least)
        steps.append(size)
    return np.vstack([rows, rows[2] + np.sign(step) * np.cumsum(steps, axis=0)])


def _pursue(state, target, omega, top):
    """Follow a moving target without lag: three equal poles, so acceleration never steps."""
    p, v, a = state
    out = np.empty((len(target) - 1, 3))
    fall = math.exp(-omega * DT)
    goals = target.tolist()
    for i, (g0, g1) in enumerate(zip(goals, goals[1:], strict=False)):
        drift = max(-.9 * top, min(.9 * top, (g1 - g0) / DT))
        # Steady speed is a third of omega times the error, so bounding the error bounds the speed.
        e = max(-3 * (top + drift) / omega, min(3 * (top - drift) / omega, g1 - drift * DT - p))
        c0, start = -e, p + e
        w = v - drift
        c1 = w + omega * c0
        c2 = (a + 2 * omega * w + omega * omega * c0) / 2
        z = (c0 + c1 * DT + c2 * DT * DT) * fall
        dz = (c1 + 2 * c2 * DT) * fall - omega * z
        a = 2 * c2 * fall - 2 * omega * (c1 + 2 * c2 * DT) * fall + omega * omega * z
        p, v = start + drift * DT + z, drift + dz
        out[i] = p, v, a
    return out


COMPANY_PACE = 17.  # as ``_pursue``'s omega
EAR_AHEAD, EAR_STAYS = 6, 20  # ticks: a stroke goes to where the ear is wanted when it gets there, and no syllable's end brings it back
STANDS = 10  # ticks without a stroke


def _steering(ticks, omega=COMPANY_PACE, leaps=False):
    """``_pursue`` without limits, for many axes at once: (3 * ticks, 3) and (3 * ticks, ticks + 1) matrices that take a
    state and the targets from that tick on to position, velocity and acceleration on each of the next ticks.
    A target that ``leaps`` has no speed of its own to follow. With one, the way there would go a quarter too far."""
    def step(p, v, a, g0, g1):
        g0 = g1 if leaps else g0
        drift, fall = (g1 - g0) / DT, math.exp(-omega * DT)
        c0, w = p - g0, v - drift
        c1 = w + omega * c0
        c2 = (a + 2 * omega * w + omega**2 * c0) / 2
        z, slope = (c0 + c1 * DT + c2 * DT**2) * fall, (c1 + 2 * c2 * DT) * fall
        return g1 + z, drift + slope - omega * z, 2 * c2 * fall - 2 * omega * slope + omega**2 * z
    one = np.array([step(*row) for row in np.eye(5)]).T
    state, goals = np.eye(3), np.zeros((3, ticks + 1))
    states, targets = [], []
    for i in range(ticks):
        state, goals = one[:, :3] @ state, one[:, :3] @ goals
        goals[:, i:i + 2] += one[:, 3:]
        states.append(state)
        targets.append(goals.copy())
    return np.concatenate(states), np.concatenate(targets)


(_FROM_STATE, _FROM_GOALS), (_, _FROM_LEAPS) = _steering(END), _steering(END, leaps=True)
_BOX = np.convolve(np.ones(13), np.ones(13)) / 169


def _craned(pitch):
    """How far the head comes forward to look up, in metres."""
    return np.clip(CRANE_M * (-pitch - CRANE_DEG), 0., CRANE_MOST_M)


def _under(s):
    """A smooth curve that never rises above ``s``: the least nearby, averaged twice."""
    wide = np.lib.stride_tricks.sliding_window_view(np.pad(s, 24, mode="edge"), 25).min(axis=1)
    return np.convolve(wide, _BOX, "valid")


def _spline(ticks, points=8):
    """Uniform cubic B-spline weights: a bounded set of control points gives a bounded smooth curve."""
    u = np.arange(ticks) / (ticks - 1) * (points - 3)
    i = np.minimum(u.astype(int), points - 4)
    f = (u - i)[:, None]
    w = np.hstack([(1 - f)**3, 3 * f**3 - 6 * f**2 + 4, -3 * f**3 + 3 * f**2 + 3 * f + 1, f**3]) / 6
    out = np.zeros((ticks, points))
    out[np.arange(ticks)[:, None], i[:, None] + np.arange(4)] = w
    return out


_SPLINE = _spline(HORIZON + 3)


class _Plan:
    """Every tick from ``PAST`` ago to the end of the tail. ``y`` is played, the rest is to resume from."""

    ARRAYS = ("y", "gaze", "torso", "company", "phase", "room", "cap", "until")

    def __init__(self, row, act):
        n = END + TAIL
        self.y = np.tile(row, (n, 1))
        self.gaze = np.zeros((n, 2, 3))  # yaw and pitch: position, velocity, acceleration
        self.gaze[:, :, 0] = row[[YAW, PITCH]]
        self.torso = np.zeros((n, 2))
        self.torso[:, 0] = row[BODY]
        self.company = np.zeros((n, 4, 9))  # position, velocity, acceleration of what the mirror adds, and where it is going
        self.phase = np.zeros((n, 2))  # clip second and playback rate
        self.room = np.ones((n, 2))  # largest size that fits: shell axes, ears
        self.cap = np.ones(n)  # what a failed check has already shown to be too large
        self.until = np.zeros((n, 9))  # when the blend on each axis ends
        self.acts = [act] * n

    def fork(self):
        other = object.__new__(_Plan)
        for name in self.ARRAYS:
            setattr(other, name, getattr(self, name).copy())
        other.acts = self.acts.copy()
        return other

    def shift(self, ticks):
        if ticks:
            for name in self.ARRAYS:
                a = getattr(self, name)
                a[:-ticks] = a[ticks:].copy()
                a[-ticks:] = a[-1]
            self.acts = self.acts[ticks:] + self.acts[-1:] * ticks


# ----- the engine ---------------------------------------------------------------------------------


class MotionStream:
    """Turns reactions into one continuous, checked 50 Hz path.

    Each tick: ``refresh`` when four have passed, then send ``sample(now)`` to the writer. ``check``
    is the writer's own ``WriterCheck``. ``admission_s`` is the measured time from calling
    ``refresh`` to its rows reaching the writer. ``learned(skill, clip_second, last_horizon)`` may
    return a playback factor and (8, 9) control points for a residual. ``mirror`` keeps somebody company:
    see ``loopy.motion.mirror`` for what to feed it and how to switch it. ``carriage`` may be set at any time to
    (mood, 0 to 1), how the body holds itself while it does nothing. None leaves it as its last gesture did.
    ``glide`` is "off", "ways", "all", "one" or "fall": whether slow ways are rested out and gone in one go, see ``loopy.motion.glide``. Her breath in a
    pause stays as it is, but with "all" that is rested out as well. With "one" a long slow way is never gone in two goes, and with "fall" she goes down
    with a slow start and a quick end besides. Whoever began with any but "off" may change ``glides`` at any time.

    ``written`` is the writer's own record of what it sent, ``Motion.written``. Every stop and every new start goes by
    it, so nobody needs to say that something else has moved the body or that the loop stood still. Without one the
    engine takes it that all it was asked for has been sent.
    """

    def __init__(self, bank, check, *, seed=0, admission_s=.04, budget_s=.006, servo_lag_s=.2,
                 learned=None, clock=time.perf_counter, written=None, glide="off"):
        from reachy_mini.kinematics.analytical_kinematics import AnalyticalKinematics

        from loopy.motion.motion import (
            antenna_step,  # the writer may import this module
        )

        self.ear_step = antenna_step
        self.bank, self.check, self.shell = bank, check, Shell(check)
        self.ik = AnalyticalKinematics(automatic_body_yaw=False).ik
        self.rng, self.life = random.Random(seed), random.Random(seed)
        self.idle_at = np.array([self.rng.uniform(0, 2 * math.pi) for _ in range(8)])[:len(IDLE)]  # eight, so that a seed still picks the clips it always did
        self.twitches, self.twitch_at = deque(maxlen=4), None  # (when, ear, degrees, how long it stays there), and when the next one is due
        self.crept = deque(maxlen=4)  # (clip, how far its ears have crept by each tick) of the last ones
        self.admission_s, self.budget_s, self.servo_lag_s = admission_s, budget_s, servo_lag_s
        self.learned, self.clock = learned, clock
        self.mirror = Mirror(seed)
        self.glide, self.glides = None if glide == "off" else Glide(self.ik), glide
        self.breath, self.roomy = np.zeros((END, 9)), True  # what of the plan is her breath, and whether there is room to be a little beside it
        self.turned, self.turned_at = deque([0.] * 80, maxlen=80), None  # how fast the gaze went round on each of the last ticks, and until when
        self.carriage, self.carried_at = None, -math.inf
        self.sag = 0.  # degrees of pitch from where the head was told to be to where it stands, as ``StreamBody`` measures them
        self.hushed = False  # company stays as it is for as long as this is set, and moves neither on nor back
        self.turn_until, self.playing_on = -math.inf, False  # until when Loopy is in a copying game, and whether it was asked to go on
        self.epoch = 0  # goes up at every stop and hold
        self.plan, self.t0, self.checked_until = None, 0., -math.inf
        self.own = written is None
        self.written = deque(maxlen=2 * PAST) if self.own else written  # (when, pose) of what was really sent, newest last
        self.known = -math.inf  # when the last of them was sent that the plan goes on from
        self.sent, self.sampled_at = None, -math.inf  # what the writer last asked for, and when on the clock of the plan
        self.given, self.alone = ({}, None), False  # tracks and beat of the last refresh, and whether one is overdue
        self.queued: _Act | None = None
        self.main = self.prior = self.nowhere = _Target("", 0., 0.)
        self.far = None  # the track that the gaze may follow as far aside as torso and neck go together
        self.flash, self.jolted_at = None, -math.inf  # (start, rows) of the reflex playing, and when it last was a start
        self.quiver = None  # (start, rows) of ears that shiver
        self.blinks = None  # and of a dip in a pose that is held
        self.beat: Beat | None = None
        self.dancer, self.song_at = Dancer(seed), -math.inf  # and when a beat was last heard
        self.steps = deque(maxlen=12)  # the clips that have last lent a dance their colour, none of which comes back so soon
        self.paused, self.paused_at = None, -math.inf  # a dance that lost its beat
        self.gentle = False  # whether she has a hat on: see ``loopy.motion.gentle``
        self.leash = None  # (degrees from the torso, degrees a second) that her gaze keeps to while somebody has her in their hands
        self.torso_dps = None  # and how fast the torso may turn at the most, if that is less than ever
        self.voiced, self.hush = False, 0.  # whether Loopy speaks, when it dances with its ears alone, and how far that has gone
        self.script, self.script_at, self.pace = (), None, 9.
        self.stance, self.home_since, self.relief = 0., None, 0.
        self.stood = 0., -math.inf  # the last stance, and since when
        self.holding, self.stopped, self.hold_until = np.zeros(9, bool), False, np.full(9, math.inf)
        self.grip = None  # since when each axis is being held, and its ``_halt``
        self.downcast, self.cranes = False, 1.
        self.travel = None, 0., np.zeros(9), np.zeros(9)  # the clip that played last, its second, and the poses it went between
        self.put_off = None  # (since when, its clip, whether there was too little time to try it smaller) of what found no room
        self.fit, self.roomier_at = 1., -math.inf  # when a way out of a pose in which nothing fits will have been gone
        self.rung = None  # of LADDER, where the time was over. The next refresh goes on from there, or it would try the same few for ever and never move
        self.stats = dict(refreshes=0, shrunk=0, gaze_held=0, settled=0, kept=0, slipped=0)
        self.took = deque(maxlen=1024)
        # Pitch where the head has some room to turn, looking down and up.
        grid = np.arange(-30., 17.5, .5)
        rows = np.zeros((len(grid), 9))
        rows[:, PITCH], rows[:, YAW] = grid, 6.
        self.pitches = []  # with the head back, as in a dance, and with it forward
        for rows[:, X] in (0., _craned(grid)):
            fits = grid[self.shell.still(rows, rows[:, BODY]) >= CLEARANCE_MM + MARGIN_MM]
            self.pitches.append((float(fits.min()), float(fits.max())))

    # What the rest of the app calls.

    def react(self, now, reaction, *, epoch=None, keep=(), asked=None):
        """Take a ``Reaction``. False when it asks for nothing or was decided before the last stop.

        ``epoch`` is ``self.epoch`` from when the decision began. ``keep`` names axes the clip must
        leave alone. ``asked`` is "left", "right" or "" for a gesture a person asked for and may count: it is
        played plainly, once, to that side. After a stop only "start" moves again. To save a startle up to 60 ms, refresh
        on this tick instead of the fourth.
        """
        if (reaction.phase == "wait" or (epoch is not None and epoch != self.epoch)
                or (self.stopped and reaction.phase != "start")):
            return False
        if reaction.skill == "hold":
            self.hold(now, seconds=reaction.hold_s or None)
            return True
        if reaction.skill in DANCES and reaction.phase == "start" and self.beat is None and now - self.song_at < SILENT_S:
            if asked is not None:  # nor does the one before go on, when somebody wants another
                self.paused = None
            return False
        self.stopped = False
        act = self.queued or (self.plan.acts[self._index(now)] if self.plan else _Act())
        if reaction.skill != act.skill or reaction.phase in ("start", "finish"):
            self.paused = None
        copies = reaction.skill == "copy_head" and reaction.phase != "finish"
        self.turn_until, self.playing_on = now + TURN_S if copies else -math.inf, asked is not None
        self.mirror.copy(reaction.about if copies and asked is not None else None)
        posture = _bearing(reaction.mood, .4 + .6 * reaction.intensity)
        # What goes on for a while is never faint. A gesture made once shows how much it is meant.
        size = .5 + .5 * reaction.intensity if reaction.skill in LOOPING else min(1., .2 + reaction.intensity)
        if reaction.skill == "daydream" and reaction.mood == "calm":  # any other mood shows by itself. It has gone over and stays there, and hardly sways
            size, posture = .3 * size, posture + (.4 + .6 * reaction.intensity) * LOLLS
        if reaction.skill in DANCES:  # seen from across the room, and with all the height there is for itself
            size, posture[[PITCH, X, Z]] = .75 + .25 * reaction.intensity, 0.
        rate = (4 / 3)**(2 * reaction.tempo - 1)
        same = reaction.skill == act.skill
        if reaction.phase == "finish":
            self._look_back()
            if act.stage == "play" and act.skill in DANCES:
                self._cut(now, self._rest(act, now))
            elif act.stage != "rest":
                self.queued = replace(self._rest(act, now), landing="soft" if act.stage == "play" else act.landing)
            return True
        if same and asked is None and (act.stage != "rest" or self.script or reaction.phase != "start"):
            self._aim(reaction, fresh=False)
            posture = act.posture if act.stays else posture
            if (act.stage != "rest" and not act.pinned
                    and (abs(size - act.size) > .05 or abs(rate - act.rate) > .05 or abs(posture - act.posture).max() > .5)):
                self.queued = replace(act, size=size, rate=rate, posture=posture, blend=.35, asked=None, then=None)
            return True
        if reaction.skill == "freeze":
            self._look_back()
            self._cut(now, _Act("freeze", "held", hold_s=reaction.hold_s, mood=reaction.mood))
            return True
        self._aim(reaction, fresh=True)
        free = np.ones(9)
        if reaction.skill in SCRIPTS:
            free[[YAW, PITCH, BODY]] = 0.
        if reaction.skill == "antenna_dance":
            free[SHELL] = 0.
        free[[FIELDS.index(k) for k in keep]] = 0.
        if copies and (self.mirror.people if asked is not None else self.mirror.moving()):  # go along with them, and see what is still owed once they have finished
            coming = self.queued or self.plan and self.plan.acts[-1]
            if not (coming and coming.skill == "copy_head" and coming.stage == "play"):  # a copy just begun is the answer. What it copies would be lost
                self.queued = _Act("copy_head", posture=posture, mood=reaction.mood, size=size, asked=asked, free=free)
            return True
        self.queued = self._cast(_Act(
            reaction.skill, "play", size=size, rate=rate, posture=posture, free=free, hold_s=reaction.hold_s,
            idle=0. if reaction.skill in MOTIONLESS else 1., blend=.45 - .25 * reaction.tempo,
            mood=reaction.mood, tempo=reaction.tempo, asked=asked), act, now)
        if reaction.skill == "shiver":  # once its ears stand, and as a layer of the plan, which has to go together with whatever comes next
            self.flash = now + .5, np.zeros((len(SHIVERS), 9))
            self.flash[1][:, EARS] = OUT * SHIVERS
        if self.queued.clip is None:
            self.queued = replace(self.queued, posture=_carried(reaction.mood, .4 + .6 * reaction.intensity))
        if same and asked is not None and act.stage == "rest" and self.queued.stays:  # come back first, or it cannot be counted
            self.queued = replace(self.queued, stage="wait", until=now + .6)
        return True

    def reflex(self, now, kind, *, bearing=None, size=1.):
        """Jump at a sound, on top of whatever is playing: "start", "catch" or "wince". False when it is ignored.

        Like a stop it takes effect on the next tick. The rest of the gesture goes on underneath and nothing is
        forgotten. ``bearing`` picks the ear nearest the sound. ``size`` is 1 for a plain one.
        """
        if self.stopped or self.holding.any() or self._astray():
            return False  # held
        self._wait(now)
        if self.alone or self._index(now) > PAST + ALONE:
            return False  # nobody plans, so the body rests, and most of the way there and back would go out unchecked
        plan, k = self.plan, self._last_sent()
        if kind == "start":
            act = self.queued or plan.acts[k]
            if act.skill in FRIGHTS and act.stage == "play" and plan.phase[k, 0] < .6:
                return False  # that is this start already
            self.jolted_at = now
        side = self.rng.choice((-1., 1.)) if bearing is None else math.copysign(1., bearing - plan.y[k, YAW])
        rows = min(1.2, max(.3, size)) * REFLEXES[kind]
        if self.gentle:  # only the ears jump
            rows = rows * np.isin(np.arange(9), EARS)
        self._jump(plan, k, rows if side > 0 else rows[:, _SWAP] * _FLIP)
        return True

    def shiver(self, now):
        """Let the ears shiver for a second in the pose they are in, held or not. This is for a pose that it only plays at holding, and whoever
        asks for that has to know: ``stop`` and ``hold`` end it on the next tick. False while the ears are busy."""
        if self.stopped or self.quiver is not None or self.plan is None or len(self.written) < 3:
            return False
        rows = np.array([row for _, row in self.written])[-3:, EARS]
        if np.ptp(rows, axis=0).max() > .5:
            return False
        out = OUT * np.where(OUT * rows[-1] > LIMIT[EARS] - 12., -1., 1.)  # an ear that hangs already goes up
        self.quiver = now, out * (QUIVERS if self.rng.random() < .5 else QUIVERS[:, ::-1])
        return True

    def blink(self, now, since=None, stands=None):
        """Dip the face once, as she does for a picture, in the pose in which she is held, and come back to just that. Whoever asks for it has to know that
        she is held for nobody but them: ``stop`` and ``hold`` end it on the next tick, wherever it has got to. ``stands`` is where the head really is.
        False while she isn't held or hasn't come to rest."""
        if self.stopped or not self.holding.all() or self.quiver is not None or self.blinks is not None or self._astray() or len(self.written) < 3:
            return False
        self._wait(now)
        times, last = np.array([t for t, _ in self.written]), np.array([row for _, row in self.written])
        if (np.ptp(last[-3:], axis=0) > .1 * SLIP).any():
            return False
        rest, hangs, aside = last[-1], 0., 0.
        if stands is not None:
            told, neck = (np.array([pose[PITCH], pose[YAW] - rest[BODY]]) for pose in (rest, stands))
            hangs, aside = np.clip((neck - SETTLES[1]) / SETTLES[0] - told, -STICKS, STICKS)
        blink = _blink(BLINK_DEG + hangs, aside, -math.copysign(LEAN_DEG, rest[YAW] - rest[BODY]))
        blink[:, EARS] *= np.where(OUT * rest[EARS] > LIMIT[EARS] - 20., -1., 1.)  # an ear that hangs already comes up
        ticks, only_ears = DT * np.arange(1, len(blink)), blink * np.isin(np.arange(9), EARS)
        lagged = np.interp(now + ticks - PAST * DT, times, last[:, BODY])
        stays = self.shell.rehearse(np.tile(rest, (len(ticks), 1)), lagged, now + DT)
        for size, leans in () if self.gentle else BLINKS:  # with a hat on it is the ears alone, as in a reflex
            rows = only_ears + size * (blink - only_ears) * np.where(np.arange(9) == ROLL, leans, 1.)
            path = rest + rows[1:]
            if ((abs(path) <= LIMIT + _EPS).all() and path[:, PITCH].max() <= max(PITCH_DOWN_MAX, rest[PITCH]) + _EPS and self._reachable(path).all()
                    and (self.shell.rehearse(path, lagged, now + DT) >= np.minimum(stays, CLEARANCE_MM + JUMP_MM) - _EPS).all()):
                break
        else:
            rows = only_ears
        since = max(now if since is None else since, self.sampled_at)  # whoever asks late gets all of it, and no leap into the middle
        self.blinks = self.t0 + math.ceil((since - self.t0) * HZ - 1e-6) * DT, rows  # on the plan's own ticks
        return True

    def _blinking(self, now):
        """What that adds on this tick."""
        since, rows = self.blinks
        at = max(0., (now - since) * HZ)
        i = int(at + 1e-6)
        return rows[-1] if i >= len(rows) - 1 else rows[i] + (rows[i + 1] - rows[i]) * max(0., at - i)

    def _blink_on(self):
        """She is held no more, so the rest of it goes on as a reflex does, on top of whatever comes now."""
        blink, self.blinks = self.blinks, None
        if self.plan is not None:
            self.flash = blink
            self.plan.y += self._flashing(0, END + TAIL)

    def _quivering(self, now):
        """What that adds to the ears on this tick."""
        since, rows = self.quiver
        at = round((now - since) * HZ)
        if at >= len(rows):
            self.quiver = None
            return 0.
        return rows[at]

    def stop(self, now):
        """Come to rest from the next tick. Every plan, intent and target is forgotten."""
        self.epoch += 1
        self.stopped, self.queued, self.paused, self.script, self.home_since = True, None, None, (), None
        self.turn_until = -math.inf
        self.mirror.copy(None)
        self.flash = self.quiver = self.blinks = None
        if not self._catch_up_with_writer(now):
            return
        k = self._grasp(now, np.ones(9, bool))
        rest = self.plan.y[-1]
        still = _Act("still", idle=0.)
        self.plan.acts[k:] = [still] * (END + TAIL - k)
        self.plan.phase[k:] = 0.
        self.plan.company[k:] = 0.
        self.main = self.prior = _Target("", rest[YAW], rest[PITCH])

    def hold(self, now, axes=HEAD, seconds=None):
        """Keep ``axes`` where they come to rest, until ``release`` or for ``seconds``. Others play on."""
        self.epoch += 1
        self.flash = self.paused = None
        mask = np.isin(FIELDS, axes)
        new = mask & (~self._held() | (self.quiver is not None) & np.isin(FIELDS, ("right", "left")))  # ears that shiver have to come to rest too
        if self.blinks is not None:
            new, self.blinks = mask | self._held(), None
        self.quiver = None if mask[EARS].any() else self.quiver
        if new.any() and self._catch_up_with_writer(now):
            self._grasp(now, new)
        self.holding |= mask
        self.hold_until[mask] = math.inf if seconds is None else now + seconds

    def release(self, axes=FIELDS):
        """End a stop, and any hold on ``axes``. The body goes back to what it was looking at."""
        self.holding &= ~np.isin(FIELDS, axes)
        self.stopped = False
        if self.blinks is not None and not self.holding.all():
            self._blink_on()

    def sample(self, now):
        """The (9,) command for this tick, once ``refresh`` has run. When no more refreshes come it soon rests."""
        if self._astray():
            self.refresh(now, self.written[-1][1], *self.given)
        self._wait(now)
        at = min(max(PAST + (now - self.t0) * HZ, 0.), END + TAIL - 1.)
        if at > PAST + ALONE and not self.alone:
            self.alone, self.blinks = True, None
            self._grasp(now, np.ones(9, bool))
        i = min(int(at + 1e-6), END + TAIL - 2)
        a, b = self.plan.y[i:i + 2]
        self.sent = a + (b - a) * max(0., at - i)
        held = self._held()
        if held.any():
            self.sent[held] = self._holding(now)[held]
        if self.quiver is not None:
            self.sent[EARS] = np.clip(self.sent[EARS] + self._quivering(now), -LIMIT[EARS], LIMIT[EARS])
        if self.blinks is not None:
            self.sent += self._blinking(now)
            if now >= self.blinks[0] + (len(self.blinks[1]) - 1) * DT:
                self.blinks = None
        planned = self.sent
        if self.glide is not None:
            self.sent = self._gliding(now, at)
        self.sampled_at = self.known = now
        if self.own:
            self.written.append((now, tuple(self.sent)))
        self._mind_the_size(i, planned)
        return self.sent.copy()

    def _gliding(self, now, at):
        """What to send in place of the planned pose, so that nothing creeps."""
        plan, i = self.plan, min(int(at + 1e-6), END + TAIL - 4)
        rows = plan.y[i:max(END, i + 4)]
        rows = rows[:-1] + max(0., at - i) * np.diff(rows, axis=0)
        rows[0], act, ahead = self.sent, plan.acts[i], DT * np.arange(len(rows))
        slow = (self.glides != "off" and act.stage == "rest" and not act.pinned and self.roomy and self.queued is None and now >= self.roomier_at
                and self.flash is None and self.main.rider is None and not self._held().any())
        until = next((n for n, a in enumerate(plan.acts[i:i + len(rows)]) if a.stage != "rest"), len(rows)) if slow else 0
        # Two of her ways are slow by design and end when they are known to: into another posture, and down again after company. Who is to go
        # one in a single go has to know of it before it begins, or the breath sets her off to its beginning.
        once = self.glides in ("one", "fall")
        left = max((a.toward[0] + CARRY_S - now for a in (plan.acts[i:i + len(rows)] if once else (act,)) if a.toward is not None), default=0.)
        tall = self.mirror.tall if self.mirror.partner is None else 0.
        rows[:, Z] -= TALL_M * self.mirror.size() * np.minimum(ahead / TALL_S[1], tall)  # the plan does not know yet that it goes on
        pauses = self.glides in ("ways", "one", "fall") and self.mirror.lively < QUIETLY and i + len(rows) <= END
        return self.glide(now, rows, until, max(left, tall * TALL_S[1]), self.breath[i:i + len(rows)] if pauses else None,
                          once=once, falls=self.glides == "fall")

    def _note_the_breath(self, now):
        """For ``_gliding``: her breath as it is in this plan, and whether the shell leaves room for being a little beside it."""
        plan, times = self.plan, self._time(np.arange(END))
        idle = np.array([act.idle for act in plan.acts[:END]]) * (1 + self.mirror.lively) * _under(plan.room[:END, 0])
        self.breath = idle[:, None] * ((np.sin(times[:, None] * _IDLE_TURN + self.idle_at) * _IDLE_SIZE) @ _IDLE_AXIS)
        rows = np.vstack([self.glide.at if self.glide.owes else plan.y[PAST], plan.y[PAST:END:7]])
        self.roomy = bool(self.shell.still(rows, rows[:, BODY]).min() >= CLEARANCE_MM + SPARE_MM)

    def refresh(self, now, command, tracks=None, audio=None):
        """Plan again and return (50, 9): this tick's command and the next 49.

        ``command`` is the last pose the writer sent. ``tracks`` maps an id to (seen_at, yaw, pitch),
        ``audio`` is a ``Beat`` or None.
        """
        began = self.clock()
        self.given, self.alone = (tracks, audio), False
        self.stats["refreshes"] += 1
        k = self._align(now, _row(command))
        self._listen(now, audio, self.queued or self.plan.acts[k])
        self._take_turn(now, self.queued or self.plan.acts[k])
        self._make_way(self.queued or self.plan.acts[k])
        self._carry(now, self.plan.acts[k])
        self._fidget(now, self.plan.acts[k])
        self._ride_along(now, tracks or {})
        for target in (self.main, self.prior):
            target.see(tracks or {}, self.mirror.partner is None or self.mirror.resting > 0)
        if self.flash is not None and now > self.flash[0] + len(self.flash[1]) * DT:
            self.flash = None
        self.holding &= now < self.hold_until
        if self.blinks is not None and not self.holding.all():
            self._blink_on()
        old, draft = self.plan, self.plan.fork()
        extra, factor = self._learn(old, k)
        landing = self.queued is not None and bool(self.queued.landing)
        if landing:
            self.queued = self._land(draft, k, self.queued)
        parts = self._stage(draft, k, self._pulse(self.queued or old.acts[k]), extra, factor)
        sizes = self._compose(draft, k, parts)
        held_back = False
        bad = np.zeros(1, bool) if self._held().all() else self._faults(draft.y, k)  # the way of a stop was checked when it was taken
        begins, self.rung = self.rung, None
        for n in range(begins or 0, 0 if landing else len(LADDER)):  # a body that is stopping gains nothing by moving elsewhere
            if not bad.any():
                break
            if n != begins and self.clock() - began > self.budget_s:
                self.rung = n
                break
            step, reach = LADDER[n]
            held_back = reach < 1
            if self.flash is not None:
                self.flash[1][:, SHELL] *= .6
            if step == "ease":
                draft.cap[k + 1:END][bad] = .75 * sizes[bad]
            draft.room[k + 1:END, 0] = np.minimum(draft.room[k + 1:END, 0], draft.cap[k + 1:END]) if step == "ease" else 0.
            if held_back:
                self._look(draft, k, reach)
            sizes = self._compose(draft, k, parts)
            bad = self._faults(draft.y, k)
        waits = hurried = False
        if bad.any() and not landing:
            clip, hurried = (self.queued or draft.acts[k]).clip, self.clock() - began > self.budget_s
            since = self.put_off[0] if self.put_off and self.put_off[1] is clip else now
            self.put_off, waits = (since, clip, hurried), now - since < PUT_OFF_S
            if hurried and self.queued is not None:  # there was no time to try it smaller, so that is where the next refresh begins
                self.plan.cap[:] = draft.cap[:] = .75 * sizes[bad].max()
        else:
            self.put_off = None
        if bad.any() and self.checked_until - now >= HORIZON * DT / 2:
            self.stats["kept"] += 1  # the plan already running was checked too, and it ends at rest
            if self.queued is not None and not landing and not hurried and now >= self.roomier_at:
                self._make_room(k)
        else:
            weight = abs(self._offsets(parts)[:, :BODY]).sum(axis=1) + _EPS
            self.fit = float((sizes * weight).sum() / weight.sum())
            if bad.any():
                self._settle(draft, k)
                self.stats["settled"] += 1
                self.fit = 0.
            if waits:  # nobody would see it now, so it waits a moment for room
                draft.acts[k + 1:] = [draft.acts[k]] * (END + TAIL - k - 1)
                draft.phase[k + 1:] = draft.phase[k]
            else:
                self.queued = None
            draft.y[END:] = draft.y[END - 1]  # never sent: without a refresh the body stops sooner
            self.plan, self.checked_until = draft, self._time(END - 1)
            self.stats["shrunk"] += self.fit < .9 and draft.acts[k + 1].stage == "play"
            self.stats["gaze_held"] += held_back
        if self.plan.acts[0].skill != "freeze":
            self.cranes = float(self.plan.acts[0].skill not in DANCES)
        self._tell_mirror(now)
        if self.glide is not None:
            self._note_the_breath(now)
        self.took.append(self.clock() - began)
        return self.plan.y[PAST:END].copy()

    def _mind_the_size(self, i, planned):
        """How far the clip that plays, or did last, has really moved the body away from its gaze."""
        act, (second, _) = self.plan.acts[i], self.plan.phase[i]
        if act.stage != "play" or act.clip is None:
            return
        yaw, pitch = self.plan.gaze[i, :, 0]
        row = planned - np.array([0., pitch, yaw, self.plan.torso[i, 0], 0., 0., self._craning(self.plan, i, i + 1)[0], 0., 0.])
        clip, last, low, high = self.travel
        if clip is not act.clip or second < last - .2:  # it begins, or comes round
            low = high = row
        self.travel = act.clip, second, np.minimum(low, row), np.maximum(high, row)

    def reaches(self, pitch):
        """Degrees that the neck may turn to the right and to the left of the torso at this height."""
        return self._reaches([pitch])

    def seen(self, skill):
        """Whether the last clip was large enough to be noticed, on the axis that says what it means if it has one."""
        share = (self.travel[3] - self.travel[2]) / NOTICED
        return bool((share[MEANT[skill]] if skill in MEANT else share.max()) >= 1)

    def status(self, now):
        """What is playing at ``now``. ``fit`` is the share of its size that this second has room for."""
        i = self._index(now)
        act, (second, rate) = (self.plan.acts[i], self.plan.phase[i].tolist()) if self.plan else (_Act(), (0., 0.))
        return dict(skill=act.skill, stage=act.stage, clip=getattr(act.clip, "id", None), second=second, rate=rate,
                    seconds=getattr(act.clip, "seconds", 0.),
                    fit=self.fit, stance=self.stance,
                    held=[f for f, h in zip(FIELDS, self._held(), strict=True) if h], epoch=self.epoch, **self.stats)

    def playing(self, now):
        """(what is played at ``now``, the second of its clip, how fast that plays), for ``motion.aloud``, which goes along with it."""
        i = self._index(now)
        return (self.plan.acts[i], *self.plan.phase[i].tolist()) if self.plan else (_Act(), 0., 0.)

    def breathes(self, now):
        """(when she next begins to breathe in, how long that breath lasts, in and out), in a pose in which she only breathes: the torso rises and sinks."""
        turn, at = float(_IDLE_TURN[-1]), float(self.idle_at[-1])
        return (2 * math.pi * math.ceil((now * turn + at) / (2 * math.pi) + .25) - math.pi / 2 - at) / turn, 2 * math.pi / turn

    # Clocks and history.

    def _time(self, i):
        return self.t0 + (i - PAST) * DT

    def _index(self, now):
        return min(max(PAST + round((now - self.t0) * HZ), 0), END + TAIL - 1)

    def _held(self):
        return np.ones(9, bool) if self.stopped else self.holding

    def _astray(self):
        """Whether the plan does not go on from the last pose sent, because somebody else made that or there is no plan."""
        return self.plan is None or bool(self.written) and self.written[-1][0] > self.known

    def _wait(self, now):
        """While the writer was held up the plan stood still too, and what is to be held has come to rest where it was."""
        lost = now - self.sampled_at - DT
        if lost < STALL_S - DT or self.sampled_at == -math.inf:
            return
        self.t0 += lost
        self.sampled_at += lost
        self.checked_until += lost
        self.plan.until += lost
        if self.glide is not None:
            self.glide.wait(lost)
        if self.flash is not None:
            self.flash = self.flash[0] + lost, self.flash[1]
        if self.blinks is not None:  # she has come to rest in the middle of it, and goes on from there
            self.blinks = self.blinks[0] + lost, self.blinks[1]
        elif self.grip is not None and (held := self._held()).any():
            k, rest = self._last_sent(), self._past(now)[-1, held]
            self.grip[1][:, held] = self.plan.y[k:, held] = rest
            self._adopt(self.plan, k, held)

    def _catch_up_with_writer(self, now):
        """Let the plan go on from what was really sent. False when nothing is known of that yet."""
        if not self._astray():
            self._wait(now)
        elif self.written:
            self._align(now, _row(self.written[-1][1]))
        return self.plan is not None

    def _past(self, now, command=None):
        """(PAST, 9): the last poses sent, a tick apart, whoever made them. Where the loop stood still counts as one tick,
        and if it did just now the body is at rest."""
        if not self.written or command is not None and abs(command - self.written[-1][1]).max() > _EPS:
            return np.tile(self.plan.y[PAST - 1] if command is None else command, (PAST, 1))
        at, rows = np.array([t for t, _ in self.written]), np.array([row for _, row in self.written])
        gaps = np.diff(at)
        gaps[gaps >= STALL_S] = DT
        ago = np.r_[-np.cumsum(gaps[::-1])[::-1], 0.]
        past = np.stack([np.interp(DT * np.arange(1 - PAST, 1), ago, axis) for axis in rows.T], axis=1)
        if now - at[-1] >= STALL_S:
            past[-3:] = rows[-1]
        return past

    def _align(self, now, command):
        """Bring the plan to ``now`` and return the last index that may no longer change."""
        astray, last = self._astray(), PAST - 1
        if not astray:
            self._wait(now)
        ticks = round((now - self.t0) * HZ)
        if self.plan is None or not 0 <= ticks < HORIZON + TAIL - 3:
            self.plan, astray = _Plan(command, self.plan.acts[-1] if self.plan else _Act()), True
            self.stance = float(command[BODY])
            here = _Target("", command[YAW], command[PITCH])
            self.main, self.prior = (here if t is self.nowhere else t for t in (self.main, self.prior))
        else:
            self.plan.shift(ticks)
            self.t0 += ticks * DT
            self.stats["slipped"] += astray
        plan = self.plan
        # The loop is never quite on the plan's 20 ms grid, so compare with what was really sent.
        off = astray | (abs(command - (plan.y[last] if self.sent is None else self.sent)) > SLIP)
        self.sent = None
        if not off.any():
            return last + min(math.ceil(self.admission_s * HZ - 1e-9), 10)
        # The writer held or was moved by something else. Start again from where it is and as fast as it goes.
        past = self._past(now, command)
        if astray:
            sent = self.written[-1][0] if self.written else now - DT
            self.sampled_at, self.known = sent if now - sent < STALL_S else now - DT, sent
            self.t0 = self.sampled_at + DT
        else:
            self.stats["slipped"] += 1
        if self.own:
            self.written.clear()
            self.written.append((self.known, tuple(command)))
        self.checked_until = now
        plan.y[:PAST, off] = past[:, off]
        if self.glide is not None:  # the plan goes on from where she really is
            self.glide.seize(off)
        speed = np.clip((past[-1] - past[-2]) / DT, -SPEED, SPEED)
        for j, axis in enumerate((YAW, PITCH)):
            if off[axis]:
                plan.gaze[last, j] = command[axis], np.clip(speed[axis], -GAZE_SPEED[j], GAZE_SPEED[j]), 0.
        if off[BODY]:
            plan.torso[last] = command[BODY], speed[BODY]
        if (held := off & self._held()).any():
            if self.blinks is not None:
                held, self.blinks = self._held(), None
            self._grasp(now, held)
        return last

    def _last_sent(self):
        """The last row the writer has had any part of. An irregular loop reads between two."""
        return int(min(max(math.ceil(PAST + (self.sampled_at - self.t0) * HZ - .01), 2), END + TAIL - 2))

    def _grasp(self, now, axes):
        """Bring ``axes`` to rest from the pose last sent, as gently as the shell allows.

        From the next tick on they only slow down. The whole way is checked, with the torso that follows late. Before the brake gets
        harder the others give way: if they would come too close only later on, the next refresh sees to that, and otherwise they slow
        down as well until it finds them room.
        """
        plan, since = self.plan, self.sampled_at
        k = int(min(max(PAST + (since - self.t0) * HZ + .01, 2), END + TAIL - 2))
        rows = self._past(now)[-3:]
        if self.glide is not None and self.glide.owes:  # nor was she where the plan had her before. A cut goes by that
            n = min(PAST, k + 1)
            plan.y[k + 1 - n:k + 1, axes] = self._past(now)[-n:, axes]
        if self.grip is None:
            self.grip = [np.full(9, since), np.tile(rows[2], (STOP_ROWS, 1))]
        self.grip[0][axes] = since
        tried, n = [], min(max(k + STOP_ROWS + PAST, END), END + TAIL)
        others, ticks = ~(axes | self._held()), (self._time(np.arange(k - 1, END + TAIL)) - since) * HZ + 2
        for way in STOPS:
            halt, path = _halt(rows, *way), plan.y.copy()
            self.grip[1][:, axes] = halt[:, axes]
            path[k - 1:, axes] = self._gripped(self._time(np.arange(k - 1, END + TAIL)))[:, axes]
            gap = self._least_gap(path, k, n)
            tried.append((gap, halt, path))
            if gap >= CLEARANCE_MM - _EPS:
                self.checked_until = self._time(END - 1)
                break
            if others.any():
                aside = path.copy()
                aside[k - 1:, others] = np.stack([np.interp(ticks, np.arange(STOP_ROWS), row) for row in halt[:, others].T], axis=1)
                if self._least_gap(aside, k, n) >= CLEARANCE_MM - _EPS:
                    later = self._least_gap(path, k, min(k + 1 + ALONE + STOP_ROWS, n)) >= CLEARANCE_MM - _EPS
                    path, self.checked_until = (path, now) if later else (aside, self._time(END - 1))
                    break
        else:  # too close already or on the way there, so the gentlest of those that come no closer, and the next refresh may not keep it
            self.checked_until = now
            best = max(gap for gap, *_ in tried)
            _, halt, path = next(t for t in tried if t[0] >= best - .02)
            self.grip[1][:, axes] = halt[:, axes]
        plan.y = np.clip(path, -LIMIT, LIMIT)
        self._adopt(plan, k, axes)
        if self.glide is not None:
            self.glide.seize(axes)
        return k

    def _least_gap(self, path, k, n):
        """The least clearance in mm on the ticks after k and before n, or 0 where the linkage or a limit ends the way."""
        rows = path[k + 1:n]
        if (abs(rows) > LIMIT + _EPS).any() or (rows[:, PITCH] > max(PITCH_DOWN_MAX, path[k, PITCH]) + _EPS).any() or not self._reachable(rows).all():
            return 0.
        return float(self.shell.rehearse(rows, self._late(path, k + 1, n), self._time(k + 1)).min())

    def _late(self, path, k, n):
        """Where the torso really is on the ticks from k on and before n: a quarter of a second behind, and that by the clock.
        While the loop stood still it had time to arrive."""
        rows = np.arange(k, n)
        torso, then = path[np.maximum(rows - PAST, 0), BODY], self._time(rows) - PAST * DT
        if self.written:
            sent = then <= self.written[-1][0]
            torso[sent] = np.interp(then[sent], [t for t, _ in self.written], [row[BODY] for _, row in self.written])
        return torso

    def _holding(self, now):
        """The held axes on this tick. The writer moves the ears its own way, so on an uneven tick they stop from where it has them."""
        was, pose = self._gripped(np.array([self.known, now]))
        ears = EARS[self._held()[EARS] & (abs(was - self.written[-1][1])[EARS] > .01)] if self.written and self.quiver is None and self.blinks is None else EARS[:0]
        if len(ears):
            self.grip[0][ears], self.grip[1][:, ears] = self.known, _halt(self._past(now)[-3:], *STOPS[0])[:, ears]
            pose = self._gripped(np.array([now]))[0]
        return pose

    def _gripped(self, times):
        since, halt = self.grip
        ticks = np.arange(STOP_ROWS)
        return np.stack([np.interp((times - t) * HZ + 2, ticks, way) for t, way in zip(since, halt.T, strict=True)], axis=1)

    def _adopt(self, plan, k, axes):
        """Let gaze and torso resume from where held axes really are."""
        k = min(k, END - 2)
        rows = plan.y[k:END]
        speed = np.diff(rows, axis=0) / DT
        for j, axis in enumerate((YAW, PITCH)):
            if axes[axis]:
                plan.gaze[k + 1:END, j] = np.c_[rows[1:, axis], speed[:, axis], np.zeros(len(speed))]
        if axes[BODY]:
            plan.torso[k + 1:END] = np.c_[rows[1:, BODY], speed[:, BODY]]
            self.stance = float(rows[-1, BODY])
        plan.gaze[END:], plan.torso[END:] = plan.gaze[END - 1], plan.torso[END - 1]

    def _carry(self, now, act):
        """At rest the body slowly takes on how it feels, and does not change its mind every moment."""
        if self.carriage is None or self.queued or act.stage != "rest" or act.until < math.inf or self._held().any() or now - self.carried_at < 2 * CARRY_S:
            return
        goal, here = self._level(_carried(*self.carriage)), act.posture if act.toward is None else act.toward[1]
        near = EARS[abs(goal - here)[EARS] < EAR_LEAST / 3]
        goal[near] = here[near]
        if abs(goal - here).max() > 1.:
            self.queued, self.carried_at = replace(act, posture=here, toward=(now, goal), mood=self.carriage[0], idle=1., landing="", blend=.3, then=None), now

    def _fidget(self, now, act):
        """Think of what the ears do next before the plan gets there. An ear twitches, or stays out for a while and comes back.
        It is quiet in between, and longer when Loopy is low or sleepy, or beside somebody who is busy."""
        pause = (3. if act.mood in LOW or act.mood == "sleepy" else 2. if self.mirror.people and not self.mirror.who else 1.) / (1 + self.mirror.lively)
        if act.stage != "rest":  # after a gesture there is stillness first
            self.twitch_at = None
            return
        if self.twitch_at is None or self.twitch_at < now - 1.:
            self.twitch_at = now + pause * (QUIET_S + self.life.expovariate(1 / LONELY_S))
        while self.twitch_at < now + 1.2 * HORIZON * DT:
            ear = 1 - self.twitches[-1][1] if self.twitches and self.life.random() < .65 else self.life.randrange(2)
            size, stay = self.life.uniform(*TWITCH), .02 if self.life.random() < TWITCH_ODDS else self.life.uniform(*PERKED_S)
            self.twitches.append((self.twitch_at, ear, size, stay))
            if self.life.random() < PAIR_ODDS:
                self.twitches.append((self.twitch_at + self.life.uniform(.1, .25), 1 - ear, .8 * size, stay))
            self.twitch_at += stay + pause * (QUIET_S + self.life.expovariate(1 / LONELY_S))

    def _twitching(self, posture, times):
        """(n, 2) degrees that the ears are out of the posture. One that hangs comes up instead."""
        rows = np.zeros((len(times), 2))
        for at, ear, size, stay in self.twitches:
            rows[:, ear] += size * _swell(times - at, TWITCH_S[0], stay, TWITCH_S[1])
        return rows * OUT * np.where(OUT * posture[EARS] < 45., 1., -1.)

    # Company.

    def _take_turn(self, now, act):
        """Once somebody has finished a movement that going along with them has not shown, give it back larger."""
        if now < self.turn_until and act.skill == "copy_head" and act.stage == "rest" and not self._held()[:BODY].any():
            clip = self._copied(now)
            if clip is not None:
                self.queued = self._echo(replace(act, stage="play", rate=1., posture=_bearing(act.mood, .6), blend=.3), clip)
                self.turn_until = now + clip.seconds + TURN_S if self.playing_on else -math.inf  # company does the rest by itself

    def _make_way(self, act):
        """While somebody tilts or sways, a gesture that only says that Loopy is there does without a tilt of its own, or nobody
        could see that it goes along with theirs. Nor does it move the head up or down, which would cost the tilt its room for a
        moment. A tilt that has been left standing is let go."""
        if act.asked is not None or act.pinned or not self.mirror.leaning():
            return
        if act.stage == "rest" and abs(act.posture[ROLL]) > MOVES_DEG:
            self.queued = replace(act, posture=act.posture * (np.arange(9) != ROLL), toward=None, blend=.5, then=None)
        elif act.skill in GIVES_WAY and act.stage in ("play", "held") and act.free[ROLL]:
            free = act.free * ~np.isin(np.arange(9), (ROLL, Z))
            self.queued = replace(act, free=free, yields=np.where(free, act.yields, 1.), then=None, blend=act.blend if act is self.queued else .5)

    def _copied(self, now):
        """What somebody has just done with their head, unless they are at the next already. It has to be fresh, or it would come in the middle of that."""
        return None if self.mirror.moving() else self.mirror.turn(now, FRESH_S)

    @staticmethod
    def _echo(act, clip):
        return replace(act, clip=clip, mirror=False, begin=0., turn=1, size=1., least=0., until=math.inf, then=None, landing="",
                       yields=_yields(clip, 1., act.free))

    def _share(self, act):
        """How much of the company layer each axis keeps under this act."""
        if act.skill == "copy_head" and self.mirror.copying is not None and not act.pinned:  # this is what was asked for
            return act.free * ~self._held() * (act.yields if act.stage == "play" else 1.)
        if self._held().any() or act.pinned or act.stage != "rest" and (act.asked is not None or act.skill in MOTIONLESS) or act.idle == 0:
            return np.zeros(9)
        if act.stage != "play":
            return np.ones(9)
        return np.zeros(9) if act.skill in FRIGHTS else np.maximum(act.yields, ATTENDS) if act.skill in ATTENTIVE else act.yields

    def _accompany(self, plan, k, offsets):
        """Steer the company layer after ``k`` toward what the mirror wants. It changes its mind with every picture,
        so unlike the others this layer moves on from where it is and never has to be blended. ``offsets`` are all the others."""
        times, n = self._time(np.arange(k - EAR_STAYS, END)), END - 1 - k
        acts, goal = [plan.acts[k]] * EAR_STAYS + plan.acts[k:END], np.zeros((len(times), 9))
        share = {id(act): self._share(act) for act in acts}
        weight = np.array([share[id(act)] for act in acts])
        somber = np.array([act.mood in SOMBER for act in acts])
        for tender in set(somber.tolist()) if weight.any() else ():
            goal += (somber == tender)[:, None] * weight * self.mirror.rows(times, tender=tender)
        if self.hushed:
            goal = np.where(weight > 0, plan.company[k, 3], 0.)
        ears = np.stack([_in_strokes(goal[:, ear], plan.company[k, 3, ear]) for ear in EARS], axis=1)
        times, weight, goal = times[EAR_STAYS:], weight[EAR_STAYS:], goal[EAR_STAYS:]
        goal[:, EARS] = ears
        if self.main.rider is not None and weight.any() and self.mirror.size() > 0:
            goal[:, SHELL] *= 1 - self.main.rider.weight(times[0])  # what else they do with their head is lost in that
            goal += weight * self.mirror.size() * self.mirror.ride.rows(times, np.r_[self.turned, plan.gaze[PAST + 1:END, 0, 1]])
        plan.company[k + 1:END, 3] = goal[1:]
        if not self._held()[EARS].any():
            free = np.array([act.idle > 0 or act.landing == "cold" and act.stage == "rest" for act in plan.acts[k:END]])
            goal[:, EARS] += free[:, None] * _beside(np.vstack([offsets[:1], offsets])[:, EARS] + goal[:, EARS])
        path = _FROM_GOALS[:3 * n, :n + 1] @ goal
        path[:, EARS] = _FROM_LEAPS[:3 * n, :n + 1] @ goal[:, EARS]
        path += _FROM_STATE[:3 * n] @ plan.company[k, :3]
        plan.company[k + 1:END, :3] = path.reshape(n, 3, 9)
        plan.company[END:] = plan.company[END - 1]

    def _tell_mirror(self, now):
        """Which of the head's movements followed somebody, and which were its own."""
        plan, at = self.plan, PAST
        head = plan.y[at, :3] - np.r_[0., plan.gaze[at, 1, 0], plan.gaze[at, 0, 0]]
        if self.blinks is not None:
            head = head + self._blinking(now)[:3]
        self.mirror.moved(now, head, head - plan.room[at, 0] * plan.company[at, 0, :3])  # as far as there was room for it
        ticks = EVERY if self.turned_at is None else min(PAST, max(0, round((now - self.turned_at) * HZ)))
        self.turned.extend(plan.gaze[at + 1 - ticks:at + 1, 0, 1])
        self.turned_at = now

    def _ride_along(self, now, tracks):
        """Whoever it looks at may be rolling about on their chair. Then it goes by where they will be and not by where they were, also while it dances."""
        ride = self.mirror.ride
        ride.see(now, self.mirror.copying or self.mirror.who, tracks, self.mirror.people, self.plan.y[PAST, [YAW, PITCH, Z]])
        ride.watch(now)
        rider, there = ride.rider(now), tracks.get(self.main.about)
        self.main.rider = rider if rider is not None and there is not None and abs(there[1] - tracks.get(rider.name, there)[1]) < 3. else None

    # The beat.

    def _listen(self, now, beat, act):
        """Take the beat as heard. A dance stops with its beat, and picks up again when that returns, unless something else has begun."""
        lost, self.beat = self.beat is not None and beat is None, beat
        self.song_at = self.song_at if beat is None else now
        if lost and act.skill in DANCES and act.stage == "play":
            self.paused, self.paused_at = act, now
            self._cut(now, _Act(act.skill, mood=act.mood))
            act = self.queued  # and the dancer counts on, instead of swaying at a pace of its own
        elif self.paused is not None and (beat is not None or self.paused.asked is not None and now - self.paused_at > BREAK_S):
            self.queued = act = self._cast(replace(self.paused, blend=.3), self.paused, now)
            self.paused = None
        dances = act.skill in DANCES and act.stage == "play"
        if dances and beat is None and now - self.song_at > (FORGET_S if act.asked is None else BREAK_S):  # there is no music, so it dances with somebody who does, or for whoever asked
            own = OWN_BEAT._replace(at=OWN_BEAT.period * math.ceil(now / OWN_BEAT.period))
            beat = beat_of(self.mirror.partner, now) or (own if act.asked is not None else None)
        self.dancer.listen(now, beat, act.skill if dances else "")
        self.hush += .3 * (self.voiced - self.hush)

    def _pulse(self, act):
        """The beat that the clip of this act keeps to."""
        return self.beat if act.skill not in DANCES else None if self.dancer.alone else self.dancer.pulse

    # Skills and gaze targets.

    def _cast(self, act, was, now):
        """Choose a clip for an act that follows ``was``, where in it to begin and which way round to play it."""
        if act.asked is None and (rows := self.mirror.ride.clip(now, act.skill)) is not None:
            return self._echo(act, Echo(f"{SPUN}{now:.2f}", rows))
        if act.skill in COPIES and (clip := self._copied(now) if act.skill == "copy_head" else self.mirror.rhythm(now)):
            return self._echo(act, clip)
        musical, avoid = act.skill in MUSICAL, was.clip
        tempo = 60 / self.dancer.pace(act.skill, self.beat) if musical and self.beat else act.tempo
        clip, skip = None, (avoid.id,) if avoid else ()
        if act.asked is not None:
            known = self.bank.clips(act.skill)
            clip = next((c for c in known if act.skill in MEANT and c.id.startswith(act.skill + ".0")), None)
            skip += tuple(c.id for c in known if c.seconds > ASKED_S)
        skip += tuple(self.steps) if act.skill in DANCES else ()
        clip = clip or self.bank.pick(act.skill, act.mood, 2 * act.size - 1, tempo, self.rng, avoid=skip)
        if clip is None:
            return replace(act, stage="rest", clip=None)
        if act.skill in DANCES:
            self.steps.append(clip.id)
        # With the neck turned, a roll the same way brings the head onto the rim. Lean the other way.
        lean = sum(clip.sample(clip.seconds * i / 16)[ROLL] for i in range(17))
        row = self.plan.y[PAST] if self.plan else np.zeros(9)
        neck = row[YAW] - row[BODY]
        mirror = lean * neck > 0 if abs(neck) > 6 and abs(lean) > 17 else self.rng.random() < .5
        if act.skill == "inspect" and abs(self.main.fixed[0] - row[YAW]) > 6:  # the ear on that side goes first
            mirror = self.main.fixed[0] < row[YAW]
        if act.asked and act.skill == "tilt":
            mirror = (lean > 0) == (act.asked == "left")
        begin = float(_marks(clip)[0]) if musical and len(_marks(clip)) > 1 and clip.tempo else 0.
        if act.skill in DANCES and act.clip is not None:  # the next move carries on from the side this one ends on
            there, here = (c.sample(at)[[YAW, BODY]].sum() for c, at in ((act.clip, act.end), (clip, begin)))
            mirror = act.mirror != (there * here < 0)
        elif act.skill in FRIGHTS and now - self.jolted_at < RECOIL_S:  # take over from the reflex and to the same side
            aside = sum(clip.sample(i * DT)[Y] for i in range(25))
            mirror, self.flash = self.flash is not None and aside * self.flash[1][:, Y].sum() < 0, None
        least = _least(clip, act.skill)
        act = replace(act, clip=clip, mirror=mirror, begin=begin, turn=1, least=least, then=None)
        yields = _yields(clip, act.scale, act.free)
        act = replace(act, yields=np.zeros(9) if act.skill in DANCES else yields[_SWAP] if mirror else yields)  # who dances keeps to the beat and to nobody
        if not act.stays:
            return act
        aside = clip.sample(clip.seconds)[YAW] * act.free[YAW]
        if abs(aside) > 5:  # turn away from the thing the way the head comes from, or toward the middle
            goal = self.main.fixed[0]
            back = row[YAW] - goal if abs(row[YAW] - goal) > 6 else -goal
            act = replace(act, mirror=aside * back < 0 if abs(back) > 6 else mirror)
        act = replace(act, posture=_bearing(act.mood, 0. if act.mood in clip.moods else LENT))
        if act.mood not in LOW or self.plan is None:
            return act
        here = row - AWAKE
        here[[YAW, PITCH, BODY]] -= *self.plan.gaze[PAST, :, 0], self.plan.torso[PAST, 0]
        here[X] -= self._craning(self.plan, PAST, PAST + 1)[0]
        ways = [(way, at) for way in ((act.mirror,) if abs(aside) > 5 else (False, True)) for at in np.arange(0., max(.1, clip.seconds - .4), .1).tolist()]
        return self._hanging(min((replace(act, mirror=way, begin=at) for way, at in ways), key=lambda a: self._apart(a, here)), row)

    @staticmethod
    def _hanging(act, row):
        """The ears may fall further from where they are and do not come up first, unless coming up is what the gesture is."""
        ears = OUT * np.array([act.clip.sample(act.clip.seconds * i / 20)[EARS] for i in range(21)])
        falls = ears[-1] > ears.max(axis=0) - 15
        return replace(act, hang=np.where(falls[::-1] if act.mirror else falls, OUT * row[EARS], -999.))

    @staticmethod
    def _apart(act, here):
        """How different the pose an act would begin with looks from ``here``."""
        pose = act.scale * act.clip.sample(act.begin)
        pose = pose[_SWAP] * _FLIP if act.mirror else pose
        return (abs(pose - here)[[ROLL, PITCH, RIGHT, LEFT]] / (9., 11., 40., 40.)).sum()

    def _next(self, act, at):
        """What follows when an act's clip, wait or hold is over. Decided once."""
        if act.then is None:
            if act.stage == "wait":
                act.then = replace(act, stage="play", until=math.inf, then=None)
            elif act.landing == "cut":
                posture = act.posture if self.paused is not None else _settled(act.posture)  # while it listens for the song not even an ear moves
                act.then = replace(act, landing="cold", posture=posture, blend=.5, then=None,
                                   until=at + (max(.1, act.hold_s - CUT_S) if act.stage == "held" else LINGER_S))
            elif act.stage == "rest" or isinstance(act.clip, Echo):
                act.then = self._rest(act, at)
            elif act.stage == "play" and act.stays and act.skill in LOOPING:
                act.then = replace(act, stage="held", until=math.inf, then=None)
            elif act.stage == "play" and (act.hold_s or (act.skill in LOOPING and act.skill not in MUSICAL)):
                act.then = replace(act, stage="held", hold_s=0., blend=.3, then=None,
                                   until=at + (act.hold_s or self.rng.uniform(.8, 2.5)))
            elif act.skill in DANCES and act.turn * act.clip.seconds < PHRASE_S and _comes_round(act):
                act.then = replace(act, turn=act.turn + 1, blend=.2, then=None)
            elif act.skill in LOOPING:
                act.then = replace(self._cast(act, act, at), stage="play", until=math.inf, blend=.35)
            else:
                act.then = self._rest(act, at)
        return act.then

    def _rest(self, act, at):
        """A gesture that is over leaves the body in the pose it reached. After a while only a trace of the mood is left,
        and the ears go straight to where they will stay."""
        ears = _carried(*(self.carriage or (act.mood, .35)))[EARS]
        if act.stage == "rest":
            posture = _carried(act.mood, .35)
            posture[EARS] = ears
            return _Act(act.skill, posture=self._level(posture), mood=act.mood, blend=RELEASE_S)
        posture, drawn = act.posture[_SWAP] * _FLIP if act.mirror else act.posture, False
        if act.clip is not None and act.skill not in MUSICAL:
            end = act.clip.sample(act.end).copy()
            end[EARS] -= self._creep(act.clip, np.array([act.end]))[0]
            drawn = act.stays and abs(end[EARS]).max() > 5.
            posture = posture + np.clip(act.scale * act.free * (end[_SWAP] * _FLIP if act.mirror else end), -LEAVE, LEAVE)
        if not drawn and not act.landing:  # where the ears are no part of the pose that stays, none is left upright
            posture = posture.copy()
            posture[EARS] = np.where(OUT * posture[EARS] < UPRIGHT, ears, posture[EARS])
        linger = SAD_LINGER_S if act.mood in SOMBER else LINGER_S
        posture = posture if act.landing else self._level(posture)
        return _Act(act.skill, posture=posture, mood=act.mood, idle=act.idle, hang=act.hang, until=at + linger, landing=act.landing, blend=.5)

    def _cut(self, now, act):
        """Stop on the next tick, wherever the body is, and stay there as ``act``."""
        if self._catch_up_with_writer(now):
            self._grasp(now, np.ones(9, bool))
        self.flash = None
        self.queued = replace(act, idle=0., landing="cut", until=now + CUT_S, blend=.3)

    def _land(self, plan, k, act):
        """Take the pose the body is in for the act's own.

        The measured head trails its command. On a cut, a command that went on to where it was heading would drag
        the head along with it, so the command comes back to where the head has got to.
        """
        x, v, _ = _motion(plan.y[k - 2:k + 1])
        base = np.zeros(9)
        base[YAW], base[PITCH] = plan.gaze[k, :, 0]
        base[X], base[BODY] = self._craning(plan, k, k + 1)[0], plan.torso[k, 0]
        if self.flash is not None:
            base += self._flashing(k, k + 1)[0]
        if act.landing == "soft":
            base += plan.company[k, 0]  # which goes on by itself
            return replace(act, posture=self._level(np.clip(x + .06 * v - base, -LEAVE, LEAVE)))
        goal = plan.y[0].copy()
        for row in plan.y[1:k + 1]:
            goal += (1 - math.exp(-DT / HEAD_LAG_S)) * (row - goal)
        goal[EARS] = (x + v * abs(v) / (1.6 * ACCEL))[EARS]
        plan.gaze[k - 2:, :, 0], plan.gaze[k - 2:, :, 1:] = plan.gaze[k, :, 0], 0.
        plan.torso[k - 2:] = plan.torso[k, 0], 0.
        plan.company[k - 2:] = 0.
        return replace(act, posture=goal - base)

    # Reflexes.

    def _jump(self, plan, k, rows):
        """Lay a reflex over the path from the row last sent, as large as the limits and the shell allow there."""
        n = min(len(rows), END + TAIL - k)
        under, over = plan.y[k - 1:k + n].copy(), np.vstack([rows[:1], rows[:n]])
        for ear, out in ((RIGHT, -1), (LEFT, 1)):
            if (out * under[:, ear]).max() + (out * rows[:, ear]).max() > LIMIT[ear]:
                rows[:, ear] *= -.6  # an ear that hangs already twitches up
        for order, top in enumerate((LIMIT, .97 * SPEED * DT, .97 * ACCEL * DT**2)):
            a, b = np.diff(under, order, axis=0), np.diff(over, order, axis=0)
            room = np.where(abs(b) > _EPS, (np.sign(b) * -a + top) / np.maximum(abs(b), _EPS), np.inf).min(axis=0)
            rows[:, SHELL] *= np.clip(room, 0., 1.)[SHELL]
            over = np.vstack([rows[:1], rows[:n]])
        path, last = plan.y.copy(), min(END, k + n)
        lagged = plan.y[np.maximum(np.arange(k + 1, last) - PAST, 0), BODY]
        gap = self.shell.rehearse(under[2:last - k + 1], lagged, self._time(k + 1))
        # Looking up and drawing back cost the most room, so they give way first.
        for nod, rest in ((1., 1.), (.6, 1.), (.3, 1.), (0., 1.), (0., .5), (0., 0.)):
            tried = rows * np.array([rest, nod, rest, rest, 1., 1., nod, rest, rest])
            path[k + 1:k + n] = under[2:] + tried[1:n]
            free = self.shell.rehearse(path[k + 1:last], lagged, self._time(k + 1)) >= np.minimum(gap, CLEARANCE_MM + JUMP_MM) - _EPS
            low = path[k + 1:last, PITCH] <= np.maximum(under[2:last - k + 1, PITCH], PITCH_DOWN_MAX) + _EPS
            if (free & low & self._reachable(path[k + 1:last])).all():
                break
        self._tame_ears(path, k)
        plan.y, self.flash = path, (self._time(k), tried)

    def _flashing(self, start, stop):
        """What the reflex adds from tick ``start`` to ``stop``."""
        began, rows = self.flash
        at = np.arange(start, stop) + round((self.t0 - began) * HZ) - PAST
        return np.where((at >= 0)[:, None], rows[np.clip(at, 0, len(rows) - 1)], 0.)

    def _look_back(self):
        if self.script and self.script[-1][1] == 0:
            self.main = self.prior
        self.script = ()

    def _aim(self, reaction, fresh):
        about = "" if reaction.about == "self" else reaction.about
        if fresh:
            self._look_back()
            self.prior = self.main
        if about or reaction.bearing is not None:
            if not about or about != self.main.about:
                pitch = self.main.fixed[1]
                here = self.main.fixed[0] if reaction.bearing is None else reaction.bearing
                self.main = _Target(about, here, SULK_PITCH if reaction.skill == "sulk" else pitch if -15 <= pitch <= -3 else -9.)
            elif fresh and reaction.skill == "look" and self.main.at is not None:  # the gaze rests a little beside whoever shifts, and a new look goes to their face
                self.main.fixed = self.main.p.copy()
            elif reaction.bearing is not None:
                self.main.place(reaction.bearing)
        elif reaction.skill in DANCES and not self.main.about and self.main.fixed[1] > -6:
            self.main = _Target("", self.main.fixed[0], -8.)  # chin up: a dip needs somewhere to go
        self.pace = DRIFTS if reaction.skill == "daydream" else min(7. + 4. * reaction.tempo, DRIFTS + 48. * reaction.tempo)  # below a tenth it takes its time
        if fresh:
            side = self.rng.choice((-1., 1.))
            self.script = tuple((s, share, side * yaw) for s, share, yaw in SCRIPTS.get(reaction.skill, ()))
            if reaction.skill in FRIGHTS:
                self.script = (AGHAST_S, 0., 0.), (0., 1., 0.)
            if reaction.skill == "double_take" and abs(self.main.fixed[0] - self.prior.fixed[0]) < ASIDE:  # it had been looking there already
                self.script = (.6, 1., math.copysign(1.5 * ASIDE, -self.main.fixed[0] or side)), (0., 1., 0.)
            if reaction.skill == "daydream":  # to where it was told, or away from here on the side with room for that
                here, (seconds, share, away) = self.prior.fixed[0], self.script[0]
                away = math.copysign(away, -here) if abs(here) > 15 else away
                self.script = () if reaction.bearing is not None else ((seconds, share, away), *self.script[1:])
            if self.script and self.script[0][1] and reaction.hold_s:
                self.script = ((reaction.hold_s, *self.script[0][1:]), *self.script[1:])
            self.script_at = None

    def _is_somebody(self, about):
        return bool(about) and self.mirror.names.get(about, about) in self.mirror.people

    def _toward(self, target, times):
        """Where to look for it. The place of a face is read from where the head stands, so to look somebody in the eyes the head has to be told
        as much less or more as it stands off."""
        path = target.path(times)
        if self._is_somebody(target.about):
            path[:, 1] -= self.sag
        return path

    def _level(self, posture):
        """No chin that a gesture or a mood has raised stays up before somebody. She would look over their head."""
        if posture[PITCH] < 0 and self._is_somebody(self.main.about):
            posture = posture.copy()
            posture[PITCH] = 0.
        return posture

    def _wanted(self, times):
        """Yaw and pitch to look at, and the yaw that will last."""
        path = self._toward(self.main, times)
        lasting = path[-1, 0]
        if self.script:
            if self.script_at is None:
                self.script_at = times[0]
            old = self._toward(self.prior, times)
            ends = np.cumsum([s for s, *_ in self.script[:-1]])
            step = np.array(self.script)[np.searchsorted(ends, times - self.script_at, side="right")]
            lasting = old[-1, 0] + self.script[-1][1] * (path[-1, 0] - old[-1, 0])
            path = old + step[:, 1:2] * (path - old)
            path[:, 0] += step[:, 2]
            if times[0] - self.script_at > ends[-1]:
                self._look_back()
        if self.downcast:
            path[:, 1] = np.maximum(path[:, 1], SULK_PITCH)
        act = self.queued or self.plan and self.plan.acts[-1]
        dances = act is not None and act.skill in DANCES
        up, down = DANCE_PITCH if dances and act.stage == "play" else self.pitches[0 if dances else 1]
        far = self.main.about and ("~" in self.main.about or self.main.about == self.far)  # a place that ``judgment.pastime`` has chosen, or a look around
        side = DANCE_YAW if dances and act.stage == "play" else LIMIT[YAW] if far else GAZE_YAW
        if self.gentle:
            up, down = max(up, -gentle.LOOKS), min(down, gentle.LOOKS)
        low, high = -side, side
        if self.leash is not None:
            low, high = (min(side, max(-side, self.stance + by)) for by in (-self.leash[0], self.leash[0]))
        return np.clip(path, (low, up), (high, down)), min(high, max(low, lasting))

    # One refresh, in order.

    def _learn(self, plan, k):
        """An optional learned touch, as a bounded smooth curve and a bounded playback factor."""
        if self.learned is None:
            return None, 1.
        factor, points = self.learned(plan.acts[k].skill, float(plan.phase[k, 0]), plan.y[PAST:END].copy())
        points = np.clip(np.nan_to_num(np.asarray(points, float)), -RESIDUAL, RESIDUAL)
        return _SPLINE @ points, min(1.15, max(.85, float(factor)))

    def _stage(self, plan, k, beat, extra, factor):
        """Lay out acts, torso and sizes. A cramped clip may wait a moment for the torso."""
        act = self.queued or plan.acts[k]
        self.downcast = act.skill in DOWNCAST and act.stage != "rest"
        fresh = self.queued is not None and self.queued.clip is not None and self._begins(self.queued, plan.acts[k])
        torso, home, stance = plan.torso.copy(), self.home_since, self.stance
        for wait in (0., .3, .6):
            if wait:
                self.queued = replace(act, stage="wait", until=self._time(k) + wait, then=None)
                self.home_since, self.stance = home, stance
                plan.torso[:] = torso
            parts = self._perform(plan, k, beat, extra, factor)
            self._turn(plan, k, parts)
            self._look(plan, k, 1.)
            self._measure(plan, k, parts, fresh)
            first = k + 1 + round(wait * HZ)
            if not fresh or self.queued.skill in DANCES or plan.room[first:first + 30, 0].mean() > .7 or abs(self.stance - torso[k, 0]) < 3:  # a song does not wait
                break
        return parts

    @staticmethod
    def _begins(new, act):
        """Whether ``new`` plays from its beginning. Otherwise it only changes the size or mood of ``act``."""
        return new.clip is not act.clip or new.asked is not None

    def _perform(self, plan, k, beat, extra, factor):
        """Clip seconds and expressive offsets, as [(start, blend or None, offsets from start - 2)]."""
        act, parts, c = plan.acts[k], [], k
        phase, rate = plan.phase[k]
        blend, runs = None, (plan.acts[k - 2].clip is act.clip and plan.acts[k - 2].stage == act.stage
                             and plan.phase[k - 2, 0] <= phase)
        if self.queued is not None:
            if self._begins(self.queued, act) or self.queued.stage != act.stage:
                phase, rate, runs = self.queued.begin, self.queued.rate, False
                if self.queued.stage == "play" and self.queued.skill in FRIGHTS and (since := self._time(k) - self.jolted_at) < RECOIL_S:
                    phase = min(max(phase, since), self.queued.clip.seconds)  # the reflex has played the beginning
            act, blend = self.queued, self.queued.blend
        while True:
            times = self._time(np.arange(c - 2, END))
            clock = self._advance(act, phase, rate, times[2:], beat, factor)
            over = clock[:, 0] >= act.end - 1e-9 if act.stage == "play" else times[2:] >= act.until - 1e-9
            stop = int(np.argmax(over)) if over.any() else len(over)
            if stop:
                lead = plan.phase[c - 2:c, 0] if runs else phase - clock[0, 1] * DT * np.array([2., 1.])
                rows = self._express(act, np.r_[lead, clock[:, 0]], times)
                if extra is not None:
                    rows = rows + extra[c - k:c - k + len(rows)]
                parts.append((c, blend, rows))
                last = min(c + stop, END - 1)
                plan.acts[c + 1:last + 1] = [act] * (last - c)
                plan.phase[c + 1:last + 1] = clock[1:last - c + 1]
            if stop == len(over):
                plan.acts[END:] = [act] * TAIL
                self._accompany(plan, k, self._offsets(parts))
                return [(c, blend, rows + plan.company[c - 2:c - 2 + len(rows), 0]) for c, blend, rows in parts]
            c, runs = c + stop, False
            late = clock[stop, 0] - act.end if act.stage == "play" else 0.  # keeps a loop on the beat
            act = self._next(act, times[2 + stop])
            phase, rate, blend = act.begin + late if act.stage == "play" else clock[stop, 0], act.rate, act.blend
            if act.stage == "play" and beat is not None and act.skill in MUSICAL:
                rate = self._musical_rate(act.clip, beat.period, rate)

    def _advance(self, act, phase, rate, times, beat, factor):
        """(n, 2) clip seconds and rates from the first time on. Rate changes are always gradual."""
        s = times - times[0]
        if act.stage != "play":
            return np.c_[np.full(len(s), phase), np.zeros(len(s))]
        goal = float(np.clip(act.rate * factor, *act.clip.rate))
        if beat is not None and act.skill in MUSICAL:
            lock = self._lock(act.clip, phase, rate, times[0] + self.servo_lag_s - SWING_EARLY_S, beat, goal)
            if lock is not None:
                span, mark, after = lock
                u = np.minimum(s / span, 1.)
                mean = (mark - phase) / span
                rates = rate * (1 - 4 * u + 3 * u**2) + mean * 6 * (u - u**2) + after * (3 * u**2 - 2 * u)
                path = phase + span * (rate * (u - 2 * u**2 + u**3) + mean * (3 * u**2 - 2 * u**3)
                                       + after * (u**3 - u**2))
                return np.c_[path + after * np.maximum(s - span, 0.), rates]
            goal = self._musical_rate(act.clip, beat.period, goal)
        fall = np.exp(-s / .25)
        return np.c_[phase + goal * s + (rate - goal) * .25 * (1 - fall), goal + (rate - goal) * fall]

    @staticmethod
    def _musical_rate(clip, period, goal, gap=None):
        """The playback rate that keeps marks on beats: one, two or half a clip beat for each."""
        gap = gap or (60 / clip.tempo if clip.tempo else None)
        fits = [r for r in (k * gap / period for k in (1., 2., .5)) if clip.rate[0] <= r <= clip.rate[1]] if gap else []
        return min(fits, key=lambda r: abs(math.log(r / goal)), default=goal)

    def _lock(self, clip, phase, rate, now, beat, goal):
        """(seconds, clip second, rate after): the easiest mark to bring onto a coming beat."""
        slow, fast = clip.rate
        marks = _marks(clip)
        ahead = np.flatnonzero(marks > phase + .06)[:6]
        first = beat.at + beat.period * math.ceil((now + .08 - beat.at) / beat.period)
        best, cost = None, math.inf
        for i in ahead.tolist():
            gap = marks[i + 1] - marks[i] if i + 1 < len(marks) else marks[i] - marks[i - 1] if i else None
            after = self._musical_rate(clip, beat.period, goal, gap)
            for j in range(4):
                span = first + j * beat.period - now
                mean = (marks[i] - phase) / span
                if not slow <= mean <= fast:
                    continue
                middle = [rate * (1 - 4 * u + 3 * u * u) + mean * 6 * (u - u * u) + after * (3 * u * u - 2 * u)
                          for u in (.25, .5, .75)]
                price = abs(math.log(mean / goal)) + abs(math.log(mean / max(rate, .05))) + .1 * j  # from a stand any pace is as good
                if price < cost and min(middle) >= .97 * slow and max(middle) <= 1.03 * fast:
                    best, cost = (span, float(marks[i]), after), price
        return best

    def _express(self, act, seconds, times):
        """Mood, clip and idle life as offsets on top of the gaze."""
        idle = act.idle * (1 + self.mirror.lively)
        rows = act.posture + idle * (np.sin(times[:, None] * _IDLE_TURN + self.idle_at) * _IDLE_SIZE) @ _IDLE_AXIS
        if act.stage == "rest" and act.idle:
            rows[:, EARS] += self._twitching(act.posture if act.toward is None else act.toward[1], times)
        if act.toward is not None:
            since, way = act.toward[0], act.toward[1] - act.posture
            begin, takes = np.full(9, since), np.full(9, CARRY_S)
            takes[EARS] = np.maximum(EAR_S, abs(way[EARS]) / EAR_PACE)
            begin[EARS[np.argmin(abs(way[EARS]))]] += EARS_APART_S
            u = np.clip((times[:, None] - begin) / takes, 0., 1.)
            rows = rows + u * u * (3 - 2 * u) * way
        if act.mirror:
            rows = rows[:, _SWAP] * _FLIP
        if act.clip is None or act.stage == "wait":
            return self._hung(act, rows)
        clip = self._recording(act.clip, seconds)
        if act.skill in MUSICAL:
            clip[:, EARS] = self._recording(act.clip, seconds - (EARS_EARLY_S - SWING_EARLY_S) * act.rate)[:, EARS]
        else:
            clip[:, EARS] -= np.sign(seconds)[:, None] * self._creep(act.clip, abs(seconds))
        if act.mirror:
            clip = clip[:, _SWAP] * _FLIP
        if act.skill in DANCES and self.dancer.pulse is not None:
            free = act.free.copy()
            free[SHELL] *= 1 - self.hush
            return rows + free * (COLOUR * clip + self.dancer.rows(times, act.scale, self.servo_lag_s))
        rows = rows + act.scale * act.free * clip
        if act.skill == "greet" and self.beat is not None:
            rows = rows + act.free * self.dancer.bounce(times, self.servo_lag_s)
        if act.skill in ATTENTIVE:  # with the chin lower the face it attends to would leave the picture, and higher it would look over them
            rows[:, PITCH] = np.clip(rows[:, PITCH], 0. if self._is_somebody(self.main.about) else -90., CHIN_DOWN)
        return self._hung(act, rows)

    @staticmethod
    def _hung(act, rows):
        """No ear comes up above where it hangs. The corner is rounded, or the ears would have to slow down for it."""
        if act.hang is not None:
            at = OUT * rows[:, EARS]
            rows[:, EARS] = OUT * (at + act.hang + np.hypot(at - act.hang, 10.)) / 2
        return rows

    def _creep(self, clip, seconds):
        """(n, 2) degrees that the ears of a clip have only crept by these seconds of it. That is left out."""
        crept = next((crept for known, crept in self.crept if known is clip), None)
        if crept is None:
            ears = np.array([clip.sample(i * DT)[EARS] for i in range(round(clip.seconds * HZ) + 1)])
            step = np.diff(ears, axis=0, prepend=ears[:1])
            fastest = np.lib.stride_tricks.sliding_window_view(np.pad(abs(step), ((12, 12), (0, 0))), 25, axis=0).max(axis=-1)
            crept = np.cumsum(np.where(fastest < CREEPS * DT, step, 0.), axis=0)
            self.crept.append((clip, crept))
        return np.stack([np.interp(seconds * HZ, np.arange(len(crept)), way) for way in crept.T], axis=1)

    @staticmethod
    def _recording(clip, seconds):
        first = clip.sample(0.)
        return np.array([clip.sample(s) if s >= 0 else 2 * first - clip.sample(-s) for s in seconds.tolist()])

    @staticmethod
    def _offsets(parts, order=0):
        """The offsets of all parts joined, for the ticks that may change, or a derivative of each part."""
        ends = [c for c, *_ in parts[1:]] + [END - 1]
        out = []
        for (c, _, rows), end in zip(parts, ends, strict=True):
            for _ in range(order):
                rows = np.gradient(rows, DT, axis=0)
            out.append(rows[3:end - c + 3])
        return np.concatenate(out)

    def _turn(self, plan, k, parts):
        """Bring the torso round when the neck would cost this second's movement its clearance."""
        held = self._held()
        if plan.acts[k + 1].pinned:
            self.stance = float(plan.torso[k, 0])
        elif held[YAW] or held[BODY]:
            self.stance = float(self.grip[1][-1, BODY]) if held[BODY] else self.stance
        else:
            self._choose_stance(plan, k, self._offsets(parts))
            if self.stance != self.stood[0]:
                self.stood = self.stance, self._time(k)
        if self._swings(plan, k):
            path, _ = self._wanted(self._time(np.arange(k, END)))
            plan.torso[k + 1:END] = _swung(*plan.torso[k], np.clip(path[:, 0], STANCES[0], STANCES[-1]))
            plan.torso[END:] = plan.torso[END - 1, 0], 0.
            return
        turn = BodyAssist()
        turn.stance, turn.speed = self.stance, self.torso_dps or turn.speed
        turn.offset, turn.velocity = plan.torso[k].tolist()
        for i in range(k + 1, END):
            turn.settle(turn.advance(DT), DT)
            plan.torso[i] = turn.offset, turn.velocity
        plan.torso[END:] = turn.offset, 0.

    def _swings(self, plan, k):
        """Whether the torso swings after somebody who rolls about, together with the head. A dance has a swing of its own, and only turns to them."""
        rider, act, held = self.main.rider, plan.acts[k + 1], self._held()
        return rider is not None and self.torso_dps is None and not (act.skill in DANCES and act.stage == "play") and rider.weight(self._time(k)) > .3 and not self.script and not act.pinned and not (held[YAW] or held[BODY])

    def _choose_stance(self, plan, k, offsets):
        """As BodyAssist.plan: move only when needed, then far enough to stay. The need includes the clip.

        Where no stance is enough, the gaze also gives a few degrees towards level, as reach.tilt_apex does.
        """
        if self.script and plan.acts[k + 1].skill in FRIGHTS:  # not a hair moves, the torso included
            self.home_since = None
            return
        times = self._time(np.arange(k + 1, END))
        path, want = self._wanted(times)
        playing = plan.acts[k + 1].stage != "rest" or abs(offsets[:, ROLL]).max() > MOVES_DEG
        if plan.acts[k + 1].skill == "daydream" and playing:  # the whole body turns away, so that the head is free to loll
            self.stance, self.home_since = float(np.clip(path[-1, 0], STANCES[0], STANCES[-1])), None
            return
        spun = getattr(plan.acts[k + 1].clip, "id", "").startswith(SPUN)
        if (plan.acts[k + 1].skill in DANCES or spun) and playing:  # its moves go as far to one side as to the other, so the torso stays under the gaze
            if abs(self.stance - want) > DANCE_TURN:
                self.stance = float(np.clip(want, STANCES[0], STANCES[-1]))
            self.home_since, self.relief = None, 0.
            return
        if self._swings(plan, k):
            self.stance, self.home_since, self.relief = float(np.clip(want, STANCES[0], STANCES[-1])), None, 0.
            return
        extremes = {int(f(offsets[:, a])) for a in (ROLL, PITCH) for f in (np.argmax, np.argmin)}
        extremes |= {int(np.argmin(offsets[:, Z])), int(np.argmax(abs(offsets[:, YAW] - offsets[:, BODY])))}
        poses = offsets[sorted(extremes)].copy()
        poses[:, YAW] += want
        stances = np.r_[self.stance, self.stance, 0., STANCES]
        room = np.r_[2., np.full(len(stances) - 1, 5.)]  # degrees to spare: to stay, then to arrive
        rows = np.repeat(poses[None], len(stances), axis=0)
        rows[:, :, BODY] += stances[:, None]
        rows[:, :, YAW] += np.sign(rows[:, :, YAW] - rows[:, :, BODY]) * room[:, None]
        level = path[-1, 1]
        # Once borrowed, keep it until the clip is over.
        least = self.relief if playing and plan.acts[k + 1] is plan.acts[k] else 0.
        for self.relief in [r for r in RELIEF if r >= least] if playing else RELIEF[:1]:
            tried = rows.copy()
            tried[:, :, PITCH] += level - math.copysign(min(self.relief, abs(level)), level)
            tried[:, :, X] = np.minimum(tried[:, :, X] + (0. if plan.acts[k + 1].skill in DANCES else _craned(level)), LIMIT[X])
            flat = tried.reshape(-1, 9)
            gaps = self.shell.still(flat, flat[:, BODY]).reshape(len(stances), -1).min(axis=1)
            clear = gaps >= CLEARANCE_MM + MARGIN_MM
            if clear.any():
                break
        if self.mirror.resting and self._time(k) - self.stood[1] < STANDS_S and plan.acts[k + 1].stage == "rest" and abs(plan.company[k + 1:END, 0, :3]).max() > MOVES_DEG / 2 and abs(self.stance - want) < 25:
            return
        if not clear[0]:
            distance = abs(stances - self.stance)
            best = (int(np.argmin(np.where(clear, distance, np.inf))) if clear[1:].any()
                    else int(np.argmax(np.where(abs(stances[1:] - want) < 25, gaps[1:], -np.inf) - .001 * abs(stances[1:] - want))) + 1)  # a wrung neck reads as room
            if distance[best] >= MIN_MOVE_DEG:
                self.stance = float(stances[best])
            self.home_since = None
        elif self.stance * want > 0 and abs(self.stance) > abs(want) + 8:
            # Left turned farther than the head by an earlier look, the torso would cramp the next gesture.
            self.stance, self.home_since = float(stances[int(np.argmin(np.where(clear, abs(stances - want), np.inf)))]), None
        elif abs(self.stance) > SLIGHT_DEG and clear[2] and not playing:
            self.home_since = times[0] if self.home_since is None else self.home_since
            if times[0] - self.home_since >= RETURN_DWELL_S:
                self.stance, self.home_since = 0., None
        else:
            self.home_since = None

    def _reaches(self, pitches):
        """How far the neck may turn each way at the least roomy of these pitches."""
        grid = np.arange(0., 53., 4.)
        rows = np.zeros((2 * len(pitches) * len(grid), 9))
        rows[:, YAW] = np.tile(np.r_[-grid, grid], len(pitches))
        rows[:, PITCH] = np.repeat(pitches, 2 * len(grid))
        rows[:, X] = _craned(rows[:, PITCH])
        gaps = self.shell.still(rows, rows[:, BODY]).reshape(len(pitches), 2, -1).min(axis=0) - CLEARANCE_MM - MARGIN_MM
        out = []
        for g in gaps:
            i = int(np.argmax(g < 0)) if (g < 0).any() else len(g)
            edge = grid[-1] if i == len(g) else 0. if i == 0 else grid[i - 1] + 4 * g[i - 1] / (g[i - 1] - g[i])
            out.append(max(0., edge - 2.))
        return out

    def _look(self, plan, k, reach):
        """Follow the target within the neck's reach of the torso. ``reach`` 0 stops where it is."""
        times = self._time(np.arange(k, END))
        path, _ = self._wanted(times)
        if plan.acts[k + 1].skill in DANCES and plan.acts[k + 1].stage == "play":
            path[:, 0] = self.stance
        here = plan.gaze[k, :, 0]
        reach = 0. if plan.acts[k + 1].pinned else reach
        level = max(self.relief, BOWED if plan.acts[k + 1].mood in SOMBER and plan.acts[k + 1].skill not in MUSICAL else 0.)
        path[:, 1] -= np.sign(path[:, 1]) * np.minimum(level, abs(path[:, 1]))
        path = here + reach * (path - here)
        left, right = self._reaches([here[1], path[-1, 1]])
        rides = self._swings(plan, k)
        if rides:  # head and torso as one, which also leaves the neck its room to lean
            twist = max(RIDE_NECK, abs(here[0] - plan.torso[k, 0]))
            left, right = min(left, twist), min(right, twist)
        body, lagged = plan.torso[k:END, 0], plan.torso[k - PAST + 1:END - PAST + 1, 0]
        low, high = np.maximum(body, lagged) - left, np.minimum(body, lagged) + right
        path[:, 0] = np.clip(path[:, 0], np.minimum(low, high), np.maximum(low, high))
        for j in range(2):
            pace, top = (RIDE_PACE, max(RIDE_DPS, GAZE_SPEED[j])) if rides and j == 0 else (self.pace, GAZE_SPEED[j])
            top = top if self.leash is None else min(top, self.leash[1])
            plan.gaze[k + 1:END, j] = _pursue(plan.gaze[k, j], path[:, j], pace, top)
        plan.gaze[END:] = plan.gaze[END - 1]

    def _leans(self, plan, b):
        """Which acts up to tick b come forward to look up, 0 or 1. A dance dips into that room, so there the head stays back.
        A freeze keeps it where it was."""
        share, shares = self.cranes, []
        for act in plan.acts[:b + 1]:
            share = share if act.skill == "freeze" else float(act.skill not in DANCES)
            shares.append(share)
        return shares

    def _craning(self, plan, a, b):
        """How far forward the head is on these ticks to look up."""
        return _craned(plan.gaze[a:b, 1, 0]) * self._leans(plan, b - 1)[a:]

    def _measure(self, plan, k, parts, fresh):
        """The largest size each tick has room for: clearance, then what gaze leaves of speed and range."""
        offsets = self._offsets(parts)
        base = np.zeros((END - k - 1, 9))
        base[:, YAW], base[:, PITCH] = plan.gaze[k + 1:END, :, 0].T
        base[:, X], base[:, BODY] = self._craning(plan, k + 1, END), plan.torso[k + 1:END, 0]
        pick = np.arange(0, len(base), 2)
        rows = (base[pick] + SIZES[:, None, None] * offsets[pick]).reshape(-1, 9)
        rows[:, X] = np.minimum(rows[:, X], LIMIT[X])  # a gesture that comes forward finds the head there already
        lagged = np.tile(plan.torso[k + 1 - PAST:END - PAST, 0][pick], len(SIZES))
        far = np.where(abs(rows[:, YAW] - rows[:, BODY]) > abs(rows[:, YAW] - lagged), rows[:, BODY], lagged)
        spare = self.shell.still(rows, far).reshape(len(SIZES), -1) - CLEARANCE_MM - MARGIN_MM
        spare += np.clip(-spare[0], 0., MARGIN_MM / 2)  # a gaze near the edge still leaves room to come away from it
        size = np.ones(len(pick))
        for i in np.flatnonzero((spare < 0).any(axis=0)):
            j = int(np.argmax(spare[:, i] < 0))
            size[i] = 0. if j == 0 else SIZES[j - 1] + .25 * spare[j - 1, i] / (spare[j - 1, i] - spare[j, i])
        room = np.minimum(np.interp(np.arange(len(base)), pick, size), 1.)
        speed, ahead = np.gradient(base, DT, axis=0), base * np.sign(offsets)
        ahead[:, X] = np.minimum(ahead[:, X], 0.)
        share = np.minimum.reduce([(top - a) / np.maximum(abs(b), _EPS) for top, a, b in (
            (.97 * self._ends(plan, k), ahead, offsets), (.9 * self._speed, abs(speed), self._offsets(parts, 1)),
            (CLIP * ACCEL, abs(np.gradient(speed, DT, axis=0)), self._offsets(parts, 2)))])
        share = np.clip(share, 0., 1.)
        if self.queued is not None and not (self.put_off and self.put_off[2] and self.put_off[1] is self.queued.clip):
            plan.cap[:] = 1.
        plan.room[k + 1:END, 0] = np.minimum.reduce([room, share[:, SHELL].min(axis=1), plan.cap[k + 1:END]])
        if self.gentle:
            plan.room[k + 1:END, 0] = np.minimum(plan.room[k + 1:END, 0], gentle.SIZE)
        plan.room[k + 1:END, 1] = share[:, EARS].min(axis=1)
        landed = self.queued is not None and bool(self.queued.landing)
        if landed:  # the body is in that pose already
            plan.room[k + 1:END] = 1.
        plan.room[END:] = plan.room[END - 1]
        if fresh or landed:
            plan.room[:k + 1] = plan.room[k + 1]

    def _compose(self, plan, k, parts):
        """Add the layers and carry every difference from what was playing smoothly to nothing.

        Returns the size used on each tick after k.
        """
        scale = np.empty((END, 9))
        scale[:, SHELL] = _under(plan.room[:END, 0])[:, None]
        scale[:, EARS] = _under(plan.room[:END, 1])[:, None]
        base = np.zeros((END, 9))
        base[:, YAW], base[:, PITCH], base[:, BODY] = *plan.gaze[:END, :, 0].T, plan.torso[:END, 0]
        lean = _craned(base[:, PITCH])
        if self.flash is not None:
            base += self._flashing(0, END)
        ends = [c for c, *_ in parts[1:]] + [END - 1]
        y = plan.y
        for (c, blend, rows), end in zip(parts, ends, strict=True):
            span = slice(c - 2, end + 1)
            source = base[span] + scale[span] * rows[:end - c + 3]
            source[:, X] += lean[span] * self._leans(plan, c + 1)[-1]  # before it began too, so that a change of lean is blended as well
            d, v, a = _motion(y[c - 2:c + 1] - source[:3])
            at = self._time(c)
            left = plan.until[c] - at if blend is None else np.full(9, blend)
            rests = plan.acts[c + 1].stage == "rest" and not plan.acts[c + 1].landing
            if blend is not None and rests:
                left[EARS] = np.maximum(EAR_S, abs(d[EARS]) / EAR_PACE)
            gap, brake, pace = (.9, .9, .9) if plan.acts[c + 1].landing == "cut" else (BLEND, BRAKE, .5)
            seconds = np.maximum.reduce([np.maximum(left, DT), np.sqrt(5.8 * abs(d) / (gap * ACCEL)),
                                         1.875 * abs(d) / (pace * self._speed), 4 * abs(v) / (brake * ACCEL)])
            if d[PITCH] * d[X] < 0 and abs(d[PITCH]) > 3:  # a chin that is down needs the head drawn back, so they leave together
                seconds[[PITCH, X]] = seconds[[PITCH, X]].max()
            t = DT * np.arange(1, end - c + 1)
            hangs = plan.acts[c + 1].hang is not None  # an ear on its way up would run on across the head
            if plan.acts[c + 1].skill in DANCES or abs(d[BODY]) > 3 or hangs:
                # Dance moves and side glances swing the slow torso far. Were it left behind the head, or let run on
                # the way it was going for as long as it takes to come back, the neck would twist into the shell.
                if plan.acts[c + 1].landing == "cut":  # to brake and to come back pull the same way here, and would add up to too much
                    seconds = np.where(d * v > 0, 1.5 * seconds, seconds)
                seconds[[YAW, BODY]] = seconds[[YAW, BODY]].max()
                shed = np.where(d * v > 0, np.minimum(np.maximum(.2, 4 * abs(v) / (brake * ACCEL)), seconds), seconds)
            else:
                shed = seconds.copy()
            on = np.zeros(9)
            if rests:  # an ear caught in the middle of a quick stroke has more speed than its way needs, and would be carried far past the end of it
                on[EARS] = np.where(d * v < 0, np.sign(v) * np.minimum(abs(v), 3 * abs(d) / seconds), 0.)[EARS]
                shed[EARS] = np.where(on == v, seconds, np.minimum(np.maximum(.2, 4 * abs(v - on) / (brake * ACCEL)), seconds))[EARS]
            y[c + 1:end + 1] = source[3:] + _quintic(d, on, 0., seconds, t) + _quintic(0., v - on, a, shed, t)
            for axis in (YAW, BODY):
                self._catch_up(y, c, end, axis)
            plan.until[c + 1:end + 1] = at + seconds
        held = self._held()
        if held.any():
            y[k + 1:END, held] = self._gripped(self._time(np.arange(k + 1, END)))[:, held]
            self._adopt(plan, k, held)
        ends = self._ends(plan, k)
        np.clip(y[k + 1:END], -ends, ends, out=y[k + 1:END])
        self._tame_ears(y, k)
        return scale[k + 1:, ROLL]

    def _ends(self, plan, k):
        """(n, 9): how far each axis may go on the ticks after k. A gesture stays near the gaze, wherever that has got to."""
        ends = np.tile(LIMIT, (END - k - 1, 1))
        ends[:, YAW] = np.minimum(np.maximum(abs(plan.gaze[k + 1:END, 0, 0]), GAZE_YAW) + ASIDE_ROOM, LIMIT[YAW])
        if self.gentle:  # and a head that is farther out already comes back by itself
            for axis, most in gentle.AXES.items():
                axis = FIELDS.index(axis)
                ends[:, axis] = max(most, abs(plan.y[k, axis]))
        ends[:, self._held()] = np.inf  # a stop goes its own way, whose end she stands at when it is over
        return ends

    @property
    def _speed(self):
        """What the writer lets her do. With a hat on it is less, and a plan that went faster would end with a jolt once the head has caught up."""
        return GENTLY if self.gentle else SPEED

    def _catch_up(self, y, c, end, axis):
        """Where what is left of an old turn and a new one add up to too much speed: as fast as allowed, and the rest once
        the new one has slowed down."""
        most = self._speed[axis]
        top, push = .98 * most, .9 * ACCEL[axis] * DT
        goals = y[c:end + 1, axis].copy()
        if (abs(np.diff(goals)) <= most * DT).all():
            return
        at, speed = goals[0], (goals[0] - y[c - 1, axis]) / DT
        for i, (last, goal) in enumerate(itertools.pairwise(goals.tolist()), c + 1):
            want = (goal - last) / DT + CATCH_UP * (last - at)
            speed += min(push, max(-push, min(top, max(-top, want)) - speed))
            y[i, axis] = at = at + speed * DT

    def _tame_ears(self, y, k):
        """Ears cannot touch the shell. Where the layers together ask too much of one, move it as the writer will."""
        for axis in EARS[self._hasty(y, k)[:, EARS].any(axis=0)].tolist():
            at, speed = y[k, axis], (y[k, axis] - y[k - 1, axis]) / DT
            for i in range(k + 1, END):
                now = self.ear_step(at, speed, y[i, axis], DT, FIELDS[axis])
                at, speed = now, (now - at) / DT
                y[i, axis] = at

    @staticmethod
    def _hasty(y, k, speed=SPEED):
        """(n, 9): where a tick after k breaks the speed or acceleration limit."""
        return ((abs(np.diff(y[k:END], axis=0)) > speed * DT * (1 + _EPS))  # a share, since some are metres
                | (abs(np.diff(y[k - 1:END], 2, axis=0)) > ACCEL * DT**2 + _EPS))

    def _faults(self, y, k):
        """(n,): ticks after k that break a limit of the head's, the shell's clearance or the kinematics."""
        rows, need = y[PAST:END], CLEARANCE_MM + (JUMP_MM if self.flash is not None else WOBBLE_MM)
        bad = self._hasty(y, k, self._speed)[:, SHELL].any(axis=1) | (y[k + 1:END, PITCH] > PITCH_DOWN_MAX + _EPS)
        if self.glide is not None and self.glide.owes:  # it begins from where she is
            y = y.copy()
            y[PAST:] += self.glide.owed(len(y) - PAST)
            rows = y[PAST:END]
        gaps = self.shell.rehearse(rows, self._late(y, PAST, END), self.t0)[k + 1 - PAST:]
        if (gaps < need - _EPS).any():
            stay = y.copy()
            stay[k + 1:] = y[k]
            put = self.shell.rehearse(stay[PAST:END], self._late(stay, PAST, END), self.t0)[k + 1 - PAST:]
            floor = np.clip(put - WOBBLE_MM, CLEARANCE_MM, need)
            if put.min() < CLEARANCE_MM - _EPS:
                # Even staying put would read too close. Then, as the writer does, allow what is no closer at rest: on no tick
                # closer than the head would be if it stayed, with the torso as late as it is. A moving head reads closer for a
                # while even on its way out.
                rest, put = (np.minimum(self.shell.still(p[k + 1:END], p[k + 1:END, BODY]), self.shell.still(p[k + 1:END], self._late(p, k + 1, END)))
                             for p in (y, stay))
                gaps = np.where(gaps < CLEARANCE_MM, rest, gaps)
                floor = np.minimum(put, CLEARANCE_MM) - (WOBBLE_MM if rest[-1] > put[-1] + 4 * WOBBLE_MM else 0.)
            bad |= gaps < floor - _EPS
        return bad | ~self._reachable(rows)[k + 1 - PAST:]

    def _reachable(self, rows):
        r, p, w = np.radians(rows[:, [ROLL, PITCH, YAW]]).T
        cr, sr, cp, sp, cw, sw = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(w), np.sin(w)
        pose = np.zeros((len(rows), 4, 4))
        pose[:, 0] = np.stack([cw * cp, cw * sp * sr - sw * cr, cw * sp * cr + sw * sr, rows[:, X]], 1)
        pose[:, 1] = np.stack([sw * cp, sw * sp * sr + cw * cr, sw * sp * cr - cw * sr, rows[:, Y]], 1)
        pose[:, 2] = np.stack([-sp, cp * sr, cp * cr, rows[:, Z]], 1)
        pose[:, 3, 3] = 1.
        return np.array([math.isfinite(sum(self.ik(m, body_yaw=b)))
                         for m, b in zip(pose, np.radians(rows[:, BODY]).tolist(), strict=True)])

    def _settle(self, plan, k):
        """Nothing passed: ease to rest where this tick is, or harder if that comes less close. The head moves toward
        more room meanwhile if it can. Without that the next plan would fail as this one did, and the body stand there for good."""
        if self._ease_out(plan, k):
            return
        rows, after, tried = plan.y[k - 2:k + 1].copy(), np.minimum(np.arange(3, END - k + 2), STOP_ROWS - 1), []
        for way in STOPS:
            path = plan.y.copy()
            path[k + 1:END] = _halt(rows, *way)[after]
            tried.append((self._least_gap(path, k, END), path))
            if not self._faults(path, k).any():
                break
        else:
            best = max(gap for gap, _ in tried)
            path = next(path for gap, path in tried if gap >= best - .02)
        plan.y = path
        self._adopt(plan, k, np.ones(9, bool))

    def _ease_out(self, plan, k):
        """Come to rest a few degrees away, on the side with the most room. False when there is no way."""
        x, v, a = _motion(plan.y[k - 2:k + 1])
        t = DT * np.arange(1, END - k)[:, None]
        rest = _braked(x, v, a, _brake_s(x, v), t)
        neck = rest[-1, YAW] - rest[-1, BODY]
        ways = np.zeros((len(WAYS_OUT), 9))
        ways[:, PITCH], ways[:, YAW] = WAYS_OUT[:, 0], -math.copysign(1., neck) * np.minimum(WAYS_OUT[:, 1], abs(neck))
        ways[:, ROLL] = -math.copysign(1., rest[-1, ROLL]) * np.minimum(WAYS_OUT[:, 2], abs(rest[-1, ROLL]))
        ways[:, X] = np.minimum(WAYS_OUT[:, 3], max(LIMIT[X] - rest[-1, X], 0.))
        ways[:, self._held()] = 0.
        ways = np.unique(ways, axis=0)
        steps = rest[-1] + np.array([0., .1, .25, .5, .75, 1.])[:, None, None] * ways
        gaps = self.shell.still(steps.reshape(-1, 9), np.full(steps.size // 9, rest[-1, BODY])).reshape(len(steps), -1)
        narrows = (gaps < np.minimum(gaps[0], CLEARANCE_MM) - WOBBLE_MM).any(axis=0)
        for way in ways[np.lexsort((-gaps[-1], narrows))][:6]:  # those first that are nowhere narrower
            plan.y[k + 1:END] = rest + way * (1 - _quintic(1., 0., 0., 1., t[:, 0]))
            if way.any() and not self._faults(plan.y, k).any():
                self._adopt(plan, k, np.ones(9, bool))
                return True
        return False

    def _make_room(self, k):
        """What is playing ends here. What was asked for is tried again on every refresh, from poses with more and more room."""
        plan = self.plan.fork()
        if self._ease_out(plan, k):
            plan.y[END:] = plan.y[END - 1]
            self.plan, self.checked_until, self.roomier_at = plan, self._time(END - 1), self._time(k) + HORIZON * DT / 2


def _row(pose):
    return np.array(astuple(pose) if isinstance(pose, Pose) else pose, float)
