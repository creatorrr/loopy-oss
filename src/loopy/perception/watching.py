"""How the people in front of Loopy hold and move themselves, from the camera frames Play already has.

    watching = Watching(calibration)
    watching.start()
    watching.offer_frame(frame, received_at=r, sequence=n, pose=pose_at_exposure, taken_at=exposure_time)
    watching.people(now)      everybody seen in the last half second, the nearest first. Empty when in doubt
    watching.events(since)    nods, shakes and waves noticed after ``since``
    watching.picture          the last picture, for whoever wants each one once
    watching.curios           what there is to look at in the room, ``curios.Curios``, if it was asked to be ``curious``
    watching.closer = True    also look for the small faces of people on a screen, a part of every picture at a time
    watching.on_screen(now)   (bearing, elevation) of each of them. They are nobody in the room, and never among ``people``
    watching.forget(now)      Loopy wakes: no picture or gesture from before now will be told

Nothing here blocks, raises or moves anything. A thread hands the newest picture to ``watching_worker.py`` in a
process of its own and turns the answer into facts. If that process dies or stalls, nobody is seen until its
successor has looked at a picture.

Everything is as in a mirror and in the robot's own signs, like ``motion.mirror.Look``: roll positive toward
Loopy's right, pitch positive down, yaw, bearing and side positive toward Loopy's left, elevation positive up.
Angles are degrees, lengths metres and times the caller's monotonic clock. Each picture is turned back into the
room with the pose the head had at that moment, so what Loopy's own head does is not taken for somebody moving.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import select
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from loopy.paths import CHECKOUT_ROOT
from loopy.perception.contact import Contact, fetched
from loopy.perception.curios import Curios
from loopy.perception.fusion import MEASURED_FOCAL_720P, Calibration
from loopy.perception.watching_worker import HEADER, PARTS

LOG = logging.getLogger("reachy.watching")
FRESH_S = .5  # what was last seen longer ago than this is not reported
FORGET_S = 5.  # and after this long the same face is a new person
SAME_DEG = 14.  # nobody gets farther than this between two sightings of them, in degrees as ``apart`` counts them
ASIDE = 12.  # degrees that a head may point past Loopy while its eyes are on her. From there on each makes that less likely by a factor of e
DOWN = 4.  # degrees of chin below looking straight at Loopy: people read a telephone at 13, and talk or listen at -9
SURE = .3  # what is less sure than this is no gesture, and nothing to mirror
NOTHING = 0, 0., 0., ()  # the last picture, when there is none
# Pictures of the real robot turn a tenth more than its telemetry says when it tilts its head: 1.13 and 1.09 in
# two sessions, matching rooms before and after. A simulated camera turns by exactly 1.
ROLL_GAIN = 1.1

# Generic symmetric head for pose estimation, in millimetres before conversion. Coordinates run right, down
# and toward the camera from the bridge of the nose. The left side mirrors the right.
_SIDE = np.array([
    (-48, 7, -16), (-20, 7, -12), (-40, 9, -14), (-28, 9, -14), (-40, 3, -12), (-28, 3, -12),
    (-60, -8, -20), (-40, -14, -10), (-20, -12, -2), (-18, -20, -2), (-40, -22, -10), (-62, -14, -20),
    (-20, 50, 5), (-10, 50, 10), (-18, 34, 3), (-15, 40, 15), (-75, 10, -65), (-75, 30, -60), (-75, 50, -55)])
_NOSE = np.array([(0, 0, 0), (0, 12, 10), (0, 25, 20), (0, 38, 30), (0, 52, 15)])
FACE = np.vstack([_SIDE, _SIDE * (-1, 1, 1), _NOSE]) / 1000
_side = [1.5] * 2 + [.1] * 4 + [.4] * 6 + [1.] * 4 + [.5] * 3  # lids blink, brows move with the expression and temples hide
FACE_WEIGHT = np.array(_side * 2 + [1.] * 5)
HEAD_M = .235  # chin to crown
HEAD_WIDE = .72
NEAR_S = 2.  # so long somebody is taken to be as near as they were, though all that shows of them is a chin
EDGE = .04  # a head that reaches higher in the picture than this is cut off
MIDDLE = np.array([0., .017, -.055])  # of the head, from the bridge of the nose
BOX_M = .16  # side of the detector's box at the face
SHOULDERS_M = .36
FALL_M = .0012  # how far the face falls for each degree of a nod: .7 to 1.5 mm in people who move by themselves


SMALL = .06  # of the picture's width at the most, for a face on a screen that somebody holds up
SCREEN_DEG, SCREEN_S = 6., 3.  # a small face so near to one of the last seconds is the same, though the laptop is moved about


class Small(NamedTuple):
    """A small face in the picture, which may be on a screen."""

    bearing: float
    elevation: float
    since: float
    at: float
    times: int = 1


class Known(NamedTuple):
    """How sure one group of facts is, 0 to 1, and when the picture that showed it was taken."""

    sure: float
    at: float


class Event(NamedTuple):
    at: float  # when the movement began. It names the event while ``until`` and ``count`` still grow
    until: float
    noticed: float  # when it could first be told, which is later by the camera's delay
    who: str
    kind: str  # nod, shake or wave
    count: int  # nods down, or turns to one side and back
    size: float  # degrees from one end to the other, for a wave head heights
    sure: float


@dataclass(frozen=True, slots=True)
class Person:
    """One person at one moment. What cannot be told is None.

    ``known`` says how sure and how old each group is: place, angles, mouth, hands, shoulders and energy.
    Boxes are x0, y0, x1, y1 as shares of the picture and may leave it. The names match the gym's ``Track``.
    """

    id: str
    seen_at: float
    born: float
    sure: float
    bearing: float
    elevation: float
    distance: float
    side: float  # to the left of where the camera is when Loopy faces forward
    head: tuple[float, float, float, float]
    whole: bool  # the picture shows all of the head
    facing: bool = False  # neither turned far aside nor bent over something
    roll: float | None = None  # these three from how this person usually holds the head
    pitch: float | None = None
    yaw: float | None = None
    usual: tuple[float, float, float] | None = None  # which is this much from level and from facing the camera
    mouth: float | None = None  # how much the lips move: under .5 at rest, above 1 talking, singing or laughing
    hands: tuple = (None, None)  # boxes, the person's right hand first
    palms: tuple = (None, None)  # each from the middle of the head, right and down in head heights, level however Loopy tilts
    lean: float | None = None  # of the shoulders, as roll and from the usual
    broad: float | None = None  # how broad they look, as a share of the usual: 0 from the side, and less from behind
    sway: float | None = None  # metres from side to side in the last 1.6 seconds
    energy: float | None = None  # 0 to 1: about .1 listening, .3 talking with the hands, .8 dancing
    contact: float | None = None  # seconds for which they have been looking straight into Loopy's eyes, 0 for not looking
    known: dict[str, Known] = field(default_factory=dict)
    kind: str = "person"
    name: str = "person"

    @property
    def look(self):
        """The arguments of ``motion.mirror.Look``, or None without a fresh and fairly sure view of the face."""
        if self.roll is None or self.known["angles"].at < self.seen_at or self.known["angles"].sure < SURE:
            return None
        angles = (float(a + b) for a, b in zip((self.roll, self.pitch, self.yaw), self.usual, strict=True))
        broad = self.broad if "breadth" in self.known and self.known["breadth"].at == self.seen_at else math.nan
        return self.seen_at, *angles, *((self.side, self.distance) if self.whole else (math.nan, math.nan)), broad


def turned(roll, pitch, yaw):
    """The matrix of a head pose in degrees."""
    (a, b, c), (d, e, f) = ([fn(math.radians(v)) for v in (roll, pitch, yaw)] for fn in (math.cos, math.sin))
    return np.array([(c * b, c * e * d - f * a, c * e * a + f * d), (f * b, f * e * d + c * a, f * e * a - c * d), (-e, b * d, b * a)])


def cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


class View:
    """One picture's place in the room."""

    def __init__(self, calibration, pose):
        self.camera, turn, mount = calibration, turned(*pose[:3]), calibration.T_head_cam
        self.turn = turn @ mount[:3, :3]
        _, self.left, self.up = (turn @ mount[:3, 3] + np.asarray(pose[6:9]) - mount[:3, 3]).tolist()  # the camera swings with the head
        size = calibration.width, calibration.height
        self.focal, self.middle, self.square = calibration.K[[0, 1], [0, 1]] / size, calibration.K[:2, 2] / size, size[0] / size[1]

    def rays(self, places):
        """Room directions, forward, left and up, of places in the picture."""
        places = np.asarray(places, float)
        if self.camera.D.any():
            import cv2

            pixels = places.reshape(-1, 1, 2) * (self.camera.width, self.camera.height)
            flat = cv2.undistortPoints(pixels, self.camera.K, self.camera.D).reshape(-1, 2)
        else:
            flat = (places - self.middle) / self.focal
        return np.column_stack((flat, np.ones(len(flat)))) @ self.turn.T

    def place(self, ray):
        """Where in the picture a room direction is."""
        x, y, z = self.turn.T @ ray
        return np.array([x / z, y / z]) * self.focal + self.middle


def facing(ray):
    """Right, down and away as rows, for looking level along a room direction."""
    away = ray / math.sqrt(ray @ ray)
    left = np.array([-away[1], away[0], 0.]) / max(math.hypot(away[0], away[1]), 1e-6)
    return np.array([-left, -cross(away, left), away])


def angles_of(m):
    """Roll, pitch and yaw that turn a head about its own axes, then nod it, then turn it about the upright."""
    return np.degrees([math.atan2(m[1, 0], m[1, 1]), math.asin(min(1., max(-1., m[1, 2]))), math.atan2(-m[0, 2], m[2, 2])])


def solve(spots, rounds=4):
    """Fit ``FACE`` to its points on the plane one metre away. Returns turn, middle, distance and the misfit in metres."""
    flat = np.column_stack((FACE, np.ones(len(FACE))))
    affine = np.linalg.solve(flat.T @ (FACE_WEIGHT[:, None] * flat), flat.T @ (FACE_WEIGHT[:, None] * spots)).T
    u, size, v = np.linalg.svd(affine[:, :3], full_matrices=False)
    turn = u @ v
    turn, scale, shift = np.vstack([turn, cross(*turn)]), size.mean(), affine[:, 3]
    n, weight = len(FACE), np.tile(FACE_WEIGHT, 2)
    slope = np.zeros((2 * n, 6))
    slope[:n, 4] = slope[n:, 5] = 1
    for _ in range(rounds):
        x, y, z = (at := FACE @ turn.T).T
        # The nose is nearer than the ears and looks larger for it.
        off = (spots * (1 - scale * z)[:, None] - scale * at[:, :2] - shift).T.ravel()
        slope[:n, 1], slope[:n, 2], slope[:n, 3] = scale * z, -scale * y, x
        slope[n:, 0], slope[n:, 2], slope[n:, 3] = -scale * z, scale * x, y
        heavy = slope.T * weight
        step = np.linalg.solve(heavy @ slope + 1e-12 * np.eye(6), heavy @ off)
        turn = _rotation(step[:3]) @ turn
        scale, shift = scale + step[3], shift + step[4:]
    return turn, shift / scale, 1 / scale, math.sqrt(float(weight @ off**2 / weight.sum())) / scale


def _rotation(v):
    angle = math.sqrt(v @ v) + 1e-12
    x, y, z = v / angle
    k = np.array([(0, -z, y), (z, 0, -x), (-y, x, 0)])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def swings(times, values, step):
    """Every move of at least ``step`` from one turning point to the next, as (begin, end, signed size)."""
    ends, low, high, way = [], 0, 0, 0
    for i, v in enumerate(values):
        low, high = i if v < values[low] else low, i if v > values[high] else high
        if way >= 0 and values[high] - v >= step:
            ends.append(high)
            way, low = -1, i
        elif way <= 0 and v - values[low] >= step:
            ends.append(low)
            way, high = 1, i
    ends.append(high if way > 0 else low)
    out = []
    for i, j in zip(ends[:-1], ends[1:], strict=True) if way else ():
        done = (values[i:j + 1] - values[i]) / (values[j] - values[i])
        begin = np.flatnonzero(done < .15)[-1]
        end = begin + np.flatnonzero(done[begin:] > .85)[0]
        out.append((float(times[i + begin]), float(times[i + end]), float(values[j] - values[i])))
    return out


def middling(x):
    """Without the pictures that stand alone, such as a blurred one."""
    return np.median(np.lib.stride_tricks.sliding_window_view(np.pad(x, 1, "edge"), 3), 1)


def softened(x):
    """The same, and without half of what goes up and down with every other picture."""
    return np.convolve(np.pad(middling(x), 1, "edge"), (.25, .5, .25), "valid")


def jumpy(x):
    """How far a signal strays from picture to picture, as landmarks do on a covered face. A smooth nod does not count."""
    return float(np.median(np.abs(np.diff(x, 4)))) / 5.6  # the deviation of plain noise


def astray(x):
    """The most a signal leaves the straight way from its beginning to its end."""
    return float(np.ptp(x - np.linspace(x[0], x[-1], len(x))))


def lively(moves, now, slowest, stay):
    """The latest unbroken row of quick swings."""
    row = []
    for begin, end, size in reversed(moves):
        if end - begin > slowest or (row[-1][0] if row else now - slowest) - end > stay:
            break
        row.append((begin, end, size))
    return row[::-1]


class Steady:
    """Smooths what barely moves and lets go of it as soon as it does."""

    def __init__(self, still_hz, per_speed):
        self.still, self.per_speed, self.at = still_hz, per_speed, None

    def __call__(self, at, x):
        x = np.asarray(x, float)
        if self.at is None or at - self.at > .5:
            self.x, self.speed = x, np.zeros_like(x)
        else:
            dt = max(at - self.at, 1e-3)
            self.speed = self.speed + (1 - math.exp(-dt / .1)) * ((x - self.x) / dt - self.speed)
            self.x = self.x + (1 - np.exp(-2 * math.pi * dt * (self.still + self.per_speed * abs(self.speed)))) * (x - self.x)
        self.at = at
        return self.x


class Usual:
    """How somebody normally holds something. Follows small lasting changes soon and a held pose hardly."""

    def __init__(self, slight, most):
        self.slight, self.most, self.first, self.value = np.array(slight), np.array(most), [], None

    def __call__(self, at, x):
        if self.value is None or len(self.first) < 8:
            self.first.append(x)
            middle = np.median(self.first, 0)
            self.value, self.at = np.where(abs(middle) > self.most, 0., middle), at  # somebody met in the middle of a tilt
        off, dt = x - self.value, min(at - self.at, .2)
        self.value, self.at = self.value + off * dt / np.where(abs(off) < self.slight, 5., 45.), at
        return self.value


@dataclass(frozen=True)
class Habit:
    """What makes swings of one signal a gesture: ``often`` of them of at least ``step``, or two of ``once``, all ``clear`` times its jitter."""

    step: float
    often: int
    once: float
    clear: float = 6.


HABITS = dict(nod=Habit(5., 3, 6.5, 4.), shake=Habit(10., 3, math.inf), wave=Habit(.14, 3, math.inf))
AT_FACE = .5  # a hand that is mostly no farther than this from the middle of the face, in head heights, rubs the nose and does not wave
QUICK_S, STAY_S = .55, .45  # the middle part of one swing, and the turn before the next
CHIN, FALL = .45, .35  # the least share that each of the two has in every swing of a nod
TURNS_S = 5.  # whoever turns round on a chair has their shoulders narrow so soon after they were broad, also when the face comes back at the other side
STEADY_DPS = 6.  # the height in the room counts half as much, about, while Loopy's own head turns this fast


def gesture(kind, at, times, raw, others, blur=1., parts=()):
    """The swings of the gesture that goes on at ``at``, as ``swings`` has them, or None.

    None of the ``others`` may stray as far meanwhile. ``parts`` are signals that ``raw`` was made of, each with the least
    share of every swing that it has to show.
    """
    habit, clean = HABITS[kind], softened if parts else middling
    signal, parts = clean(raw), [(clean(part), least) for part, least in parts]
    moves = lively(swings(times, signal, habit.step * blur), at, QUICK_S, STAY_S)
    for k in range(len(moves), 0, -1):
        begin, end, size = moves[k - 1]
        i, j = np.searchsorted(times, (begin, end))
        if any((part[j] - part[i]) / size < least for part, least in parts):
            moves = moves[k:]
            break
    sizes = [abs(size) for *_, size in moves]
    if len(moves) < habit.often and not (len(moves) > 1 and min(sizes[-2:]) > habit.once * blur):
        return None
    during = (times >= moves[0][0]) & (times <= moves[-1][1])
    if any(astray(middling(other)[during]) > np.mean(sizes) for other in others):
        return None
    around = raw[(times > moves[0][0] - .3) & (times < moves[-1][1] + .3)]
    return moves if len(around) > 6 and np.mean(sizes) >= habit.clear * jumpy(around) else None


def nodding(at, times, roll, pitch, yaw, height, spin, shoulders=None):
    """The same for a nod, in which the chin goes down and the face falls. Either alone is mostly something else.

    The landmarks follow a small nod only just, and the blurred ones of a turning camera hardly. The face's height, in metres,
    is as clear and owes nothing to them, but in the room it is only as sure as what is known of Loopy's own movement. Above
    the ``shoulders``, which are in the same picture, it is sure at any time.
    """
    own, seen = float(np.mean(spin[-20:])), np.zeros(1) if shoulders is None else np.isfinite(shoulders)
    if seen.mean() > .8:
        height, trust = height - np.interp(times, times[seen], shoulders[seen]), 1.
    else:
        trust = math.exp(-own / STEADY_DPS)
    fall = -height / FALL_M
    aside = max(0., abs(float(np.median(roll[-15:]))) - 20) / 20  # a head lying on its side
    return gesture("nod", at, times, (pitch + trust * fall) / (1 + trust), (yaw, roll), 1 + own / (30 + 30 * trust) + aside,
                   ((pitch, CHIN), (fall, FALL * (2 * trust - 1))))


class _Track:
    """What is remembered of one person between pictures."""

    def __init__(self, ident, at):
        self.id, self.born, self.person, self.known = ident, at, None, {}
        self.turning, self.usual = Steady(2., .12), Usual((4., 4., 5.), (8., 40., 15.))
        self.shoulders, self.upright = Steady(1.5, .1), Usual((3.,), (8.,))
        self.near_at = at  # when something last showed how far away they are
        self.breadth, self.contact = 0., Contact()  # of the shoulders in metres, when they face Loopy, and since when they look into her eyes
        self.wide = deque(maxlen=150)  # (when, how broad they looked), however far away that was
        self.place = Steady((3., 3., 1.), (.3, .3, 3.))
        self.heads, self.palms, self.lips, self.spots, self.paces, self.sides = (deque(maxlen=90) for _ in range(6))
        self.events, self.counted = {}, {}  # the latest of each kind, and when its last counted swing began

    def expected(self, at):
        """Bearing, elevation and distance by then, if they go on as they did."""
        ahead = min(max(at - self.place.at, 0.), .5)
        return self.place.x + self.place.speed * (ahead, ahead, 0)  # distance is too rough to have a speed

    def whole(self, view, at, found):
        """This sighting as theirs: a face that is only the lower part of a near one stands for all of it."""
        return found if found["box"] is None else _under_the_edge(view, found, self.expected(at), at - self.near_at < NEAR_S)

    def see(self, at, now, found, view, spin):
        """Take in one sighting, a dict from ``sightings``. Quick turns of Loopy's own head make everything less sure."""
        calm, self.now = math.exp(-spin / 120), now
        if self.person is not None and found["box"] is not None:
            whole, found = found, self.whole(view, at, found)
            self.near_at = at if found is whole else self.near_at
        sure = found["sure"] * calm
        bearing, elevation, far = (float(v) for v in self.place(at, [found["bearing"], found["elevation"], found["distance"]]))
        side = view.left + far * math.cos(math.radians(elevation)) * math.sin(math.radians(bearing))
        x0, y0, x1, y1 = found["head"]
        facts = dict(id=self.id, seen_at=at, born=self.born, sure=sure, bearing=bearing, elevation=elevation, distance=far, side=side,
                   head=found["head"], whole=min(x0, y0) > 0 and max(x1, y1) < 1, hands=found["hands"],
                   palms=tuple(palm and palm[2:] for palm in found["palms"]))
        self.known["place"] = Known(sure, at)
        gaze = found["gaze"]
        if any(found["hands"]):
            self.known["hands"] = Known(found["hands_sure"] * calm, at)
        if (angles := found["angles"]) is not None:
            held = self.turning(at, angles)
            usual = self.usual(at, held)
            facts.update(zip(("roll", "pitch", "yaw"), (held - usual).tolist(), strict=True), usual=tuple(usual.tolist()),
                         facing=bool(abs(held[2]) < 40 and held[1] - elevation < DOWN))
            if gaze is not None:  # lids that look down on a telephone can pass for eyes that look here, and so can eyes on a screen beside her
                gaze = gaze / (gaze + (1 - gaze) * math.exp(max(0., abs(held[2]) - ASIDE))) if facts["facing"] else 0.
            self.known["angles"] = Known(found["angles_sure"] * calm, at)
            shown = max(0., min(x1, 1) - max(x0, 0)) * max(0., min(y1, 1) - max(y0, 0)) / ((x1 - x0) * (y1 - y0))
            if found["angles_sure"] * calm > .5 and shown > .85:
                self.heads.append((at, *angles, spin, found["elevation"], found["low"], found["distance"], found["wide"], view.up))
            self.lips.append((at, found["lips"]))
            facts["mouth"] = self._talking(at)
            self.known["mouth"] = Known(self.known["angles"].sure, at)
        elif self.person is not None and at - self.known.get("angles", Known(0, -math.inf)).at < FRESH_S:
            facts.update({name: getattr(self.person, name) for name in ("roll", "pitch", "yaw", "usual", "mouth")})
        facts["contact"] = self.contact(at, gaze)
        if (lean := found["shoulders"]) is not None:
            held = self.shoulders(at, [lean])
            facts["lean"] = float((held - self.upright(at, held))[0])
            self.known["shoulders"] = Known(found["shoulders_sure"] * calm, at)
        if found["breadth"] is not None and found["box"] is not None:  # without a face nobody can tell how far away they are
            broad = found["breadth"] * far
            gap = min(at - self.known["breadth"].at, .2) if "breadth" in self.known else .2
            self.breadth = self.breadth or broad
            self.breadth += (broad - self.breadth) * gap / (.6 if broad > self.breadth else 40.)  # nobody grows, so whoever looks narrow has turned
            self.wide.append((at, found["breadth"]))
            # Half a face at the edge of the picture looks twice as far away, and what is reckoned with that has not turned. Shoulders that turn get narrow by themselves.
            widest = max(.05, *(wide for t, wide in self.wide if at - t < TURNS_S))
            facts["broad"] = max(broad / max(.1, self.breadth), found["breadth"] / widest)
            self.known["breadth"] = Known(found["shoulders_sure"] * calm, at)
        for kind, palm in zip(("right", "left"), found["palms"], strict=True):
            if palm is not None:
                self.palms.append((at, kind, *palm))
        nose = np.radians(angles) * .1 if angles is not None else np.full(3, np.nan)  # how far a turn moves it
        palms = [v * HEAD_M / 2 for palm in found["palms"] for v in (palm[2:] if palm else (math.nan,) * 2)]
        self.spots.append((at, np.array([side, far * math.radians(elevation), *nose, *palms])))
        self.sides.append((at, side))
        lately = [there for t, there in self.sides if at - t < 1.6]
        if len(lately) > 8:
            facts["sway"] = float(np.ptp(middling(lately)))
        facts["energy"] = self._energy(at)
        self.known["energy"] = Known(sure, at)
        self.person = Person(**facts, known={k: v for k, v in self.known.items() if at - v.at < FRESH_S})
        self._gestures(at)

    def _talking(self, at):
        rows = np.array([(t, *gap) for t, gap in self.lips if at - t < .8])
        if len(rows) < 5:
            return None
        return float((np.abs(np.diff(rows[:, 1:], axis=0)).sum() / (rows[-1, 0] - rows[0, 0])) / .04)

    def _energy(self, at):
        """From how far head, nose and hands got in the last fifth of a second, over the last second."""
        while len(self.spots) > 1 and at - self.spots[1][0] >= .2:
            self.spots.popleft()
        then, spot = self.spots[0]
        if at - then < .15:
            return None
        self.paces.append((at, float(np.nansum(np.abs(self.spots[-1][1] - spot))) / (at - then)))
        lately = [pace for t, pace in self.paces if at - t < 1.]
        return 1 - math.exp(-sum(lately) / len(lately) / .5)

    def _gestures(self, at):
        for rows in (self.heads, self.palms):
            while rows and at - rows[0][0] > 3:
                rows.popleft()
        if len(self.heads) > 5:
            times, roll, pitch, yaw, spin, elevation, low, off, wide, up = np.array(self.heads, float).T
            sure, far, seen = self.known["angles"].sure, self.person.distance, np.isfinite(wide)
            if seen.any():
                # On a chair that rolls, a face looks higher whenever it is nearer. A chin that goes down makes the face look farther away,
                # and a trunk that turns the shoulders, so somebody is only as much nearer as both of them say.
                face, body = np.log(off / np.median(off)), np.log(np.median(wide[seen]) / np.interp(times, times[seen], wide[seen]))
                far = far * np.exp(np.clip(face, np.minimum(body, 0), np.maximum(body, 0)))
            height, shoulders = (far * np.sin(np.radians(angle)) + up for angle in (elevation, low))
            self._note("nod", nodding(at, times, roll, pitch, yaw, height, spin, shoulders), sure)
            # A blurred picture and a head lying on its side make yaw unreliable, so ask for more.
            blur = 1 + float(np.mean(spin[-15:])) / 60 + max(0., abs(float(np.median(roll[-15:]))) - 20) / 20
            self._note("shake", gesture("shake", at, times, yaw, (pitch, roll), blur), sure)
        for hand in ("right", "left"):
            rows = np.array([(t, x, y) for t, side, x, y, _, palm in self.palms if side == hand and palm < 1.])  # held up beside the head
            moves = gesture("wave", at, *rows[:, :2].T, (rows[:, 2],)) if len(rows) > 5 else None
            if moves and np.median(np.hypot(*rows[rows[:, 0] >= moves[0][0], 1:].T)) > AT_FACE:
                self._note("wave", moves, self.known["place"].sure)

    def _note(self, kind, moves, sure):
        if moves is None or sure < SURE:
            return
        last = self.events.get(kind)
        if last is None or moves[0][0] - last.until > STAY_S + QUICK_S:
            last, self.counted[kind] = Event(moves[0][0], 0., self.now, self.id, kind, 0, 0., 0.), (-math.inf, 0)
        since, number = self.counted[kind]
        new = [begin for begin, *_ in moves if begin > since + .1]  # the beginning of a swing still shifts while it grows
        self.counted[kind] = max([since, *new]), number + len(new)
        self.events[kind] = last._replace(until=moves[-1][1], count=(number + len(new)) // 2,
                                          size=float(np.mean([abs(size) for *_, size in moves])), sure=sure)


def sightings(view, seen):
    """Everybody in one answer of the worker, as the places and angles that ``_Track`` takes in."""
    out = []
    bodies = [np.array(body, float) for body in seen["bodies"]]
    for x0, y0, x1, y1, sure, marks, lips, *gaze in seen["faces"]:
        found = _face(view, marks, lips) if marks is not None else None
        if found is None:
            middle = np.array([(x0 + x1) / 2, y0 + .4 * (y1 - y0)])
            found = _somebody(view, middle, BOX_M * view.focal[1] / (y1 - y0))
        found.update(sure=sure, box=(x0, y0, x1, y1), gaze=gaze[0] if gaze else None)
        for there in filter(None, (_by_shoulders(view, body) for body in bodies)):
            if abs(found["bearing"] - there["bearing"]) < math.degrees(HEAD_M / 2 / there["distance"]):  # or it is somebody behind them, whom the edge cuts off as well
                found = _under_the_edge(view, found, _place(there))
        mine = min(bodies, key=lambda b: _gap(b, found), default=None)
        if mine is not None and _gap(mine, found) < .6:
            bodies = [b for b in bodies if b is not mine]
            found["body"] = mine
        out.append(found)
    faces = tuple(out)
    for body in bodies:  # somebody who has turned away
        there = _by_shoulders(view, body)
        if there is not None and not any(_gap(body, found) < 1.2 for found in faces):
            out.append(there | dict(sure=float(body[:5, 2].mean()) * .6, body=body))
    hands = [np.array(hand, float) for hand in seen["hands"]]
    for found in out:
        _limbs(view, found, hands)
    _loose(view, out, hands)
    for found in out:
        found["palms"] = tuple(None if hand is None else _beside(view, found, hand) for hand in found["hands"])
        if any(palm and min(math.hypot(*palm[:2]), math.hypot(*palm[2:])) < .4 for palm in found["palms"]):
            found["angles_sure"] = .4 * found.get("angles_sure", 0.)  # a hand hides the face, and landmarks guess what is behind it
        half = .09 / found["distance"] * view.focal
        found["hands"] = tuple(None if hand is None else (*(hand[:2] - half).tolist(), *(hand[:2] + half).tolist()) for hand in found["hands"])
    return out


def _face(view, marks, lips):
    rays = view.rays(marks)
    axes = facing(rays.mean(0))
    flat = rays @ axes.T
    turn, shift, distance, misfit = solve(flat[:, :2] / flat[:, 2:])
    if not (misfit < .012 and .12 < distance < 8.):
        return None
    right, down, near = turn @ MIDDLE + (*shift, 0.)
    ray = np.array([right, down, distance - near])
    found = _somebody(view, view.place(axes.T @ ray), float(np.linalg.norm(ray)))
    flat = view.rays(lips) @ axes.T
    lips = flat[:, :2] / flat[:, 2:] * distance
    sure = math.exp(-(misfit / .006)**2) * min(1., 1.6 / distance)
    angles = angles_of(turn)
    angles[1] *= 1.24 + .0065 * angles[1]  # the landmarks follow a nod only part of the way, less so looking down
    sure *= min(1., max(.1, (50 - abs(angles[2])) / 15))  # half a face makes up a tilt of 10 degrees and more
    return found | dict(angles=angles, angles_sure=sure, lips=(math.dist(*lips[2:4]), math.dist(*lips[4:])))


def _somebody(view, middle, distance):
    ray = view.rays([middle])[0]
    half = np.array([HEAD_WIDE, 1.]) * HEAD_M / 2 / distance * view.focal
    return dict(bearing=math.degrees(math.atan2(ray[1], ray[0])), elevation=math.degrees(math.atan2(ray[2], math.hypot(ray[0], ray[1]))),
                distance=distance, box=None, head=(*(middle - half).tolist(), *(middle + half).tolist()), angles=None, body=None,
                gaze=None, hands=[None, None], hands_sure=0., shoulders=None, shoulders_sure=0., low=None, wide=None, breadth=None)


def _under_the_edge(view, found, place, sure=True):
    """Somebody whose eyes the upper edge has cut off: as far as at ``place``, where they are taken to be, and as high up as the chin says.

    A whole face is then found in what is left of it, at the edge or anywhere between nose and chin. It looks far away, and thrown back
    by 20 to 35 degrees, and one person would count as two. ``sure`` is whether anything has lately shown that they are as near as that.
    """
    (x0, y0, x1, y1), far, own = found["box"], place[2], found["body"] is not None and _by_shoulders(view, found["body"])
    part = sure and not (own and found["distance"] < 1.4 * own["distance"]) and _within(view, ((x0 + x1) / 2, (y0 + y1) / 2), place)
    if found["distance"] < 1.12 * far or y0 > .3 * (y1 - y0) and not part:
        return found
    there = _somebody(view, np.array([(x0 + x1) / 2, y1 - HEAD_M / 2 / far * view.focal[1]]), far)
    return found | {name: there[name] for name in ("bearing", "elevation", "distance", "head", "angles")} | dict(palms=(None, None))


def _within(view, spot, place):
    """Whether this spot of the picture is in a head at that place in the room which the upper edge cuts off."""
    bearing, elevation = np.radians(place[:2])
    ray = np.array([math.cos(elevation) * math.cos(bearing), math.cos(elevation) * math.sin(bearing), math.sin(elevation)])
    if (view.turn.T @ ray)[2] < .1:  # behind the camera, or nearly
        return False
    middle, half = view.place(ray), np.array([HEAD_WIDE, 1.]) * HEAD_M / 2 / place[2] * view.focal
    return bool(middle[1] - half[1] < EDGE and (abs(spot - middle) < half).all())


def _by_shoulders(view, body):
    """Where somebody is, by nose, ears and shoulders alone, or None when too little of them shows."""
    width = abs(body[3, 0] - body[4, 0]) * view.square
    if body[:3, 2].max() > .4 and body[3:5, 2].min() > .4 and width > .05:
        return _somebody(view, np.average(body[:3, :2], axis=0, weights=body[:3, 2]), SHOULDERS_M * view.focal[1] / width)
    return None


def _place(found):
    return found["bearing"], found["elevation"], found["distance"]


def _beside(view, found, hand):
    """A palm and its fingertips from the middle of the head, right and down, in head heights. Level in the room, however Loopy tilts."""
    x0, y0, x1, y1 = found["head"]
    rays = view.rays([((x0 + x1) / 2, (y0 + y1) / 2), hand[3:5], hand[:2]])
    flat = rays @ facing(rays[0]).T
    return tuple((flat[1:, :2] / flat[1:, 2:] * found["distance"] / HEAD_M).ravel().tolist())


def _gap(body, found):
    """From a body's head to somebody's, in head heights."""
    x0, y0, x1, y1 = found["head"]
    if body[:3, 2].max() < .2:
        return math.inf
    x, y = np.average(body[:3, :2], axis=0, weights=body[:3, 2])
    return math.hypot((x - (x0 + x1) / 2) * .72 / (x1 - x0), (y - (y0 + y1) / 2) / (y1 - y0))


def _limbs(view, found, hands):
    """Give somebody the shoulders of their body and the hands at the ends of its arms. Takes those out of ``hands``."""
    body = found["body"]
    if body is None:
        return
    if (sure := body[3:5, 2].min()) > .3:
        middle = view.rays([body[3:5, :2].mean(0)])[0]
        right, left = view.rays(body[3:5, :2]) @ facing(middle).T
        level = left / left[2] - right / right[2]
        inside = .03 < body[3:5, 0].min() and body[3:5, 0].max() < .97  # or the edge of the picture makes them narrow
        found.update(breadth=float(level[0]) if inside else None, shoulders_sure=float(sure))
        if level[0] > .02:  # otherwise seen from the side
            found.update(shoulders=math.degrees(math.atan2(level[1], level[0])),
                         low=math.degrees(math.atan2(middle[2], math.hypot(middle[0], middle[1]))), wide=float(level[0]))
    reach = (found["head"][3] - found["head"][1]) * .8
    for k, (elbow, wrist) in enumerate(((5, 7), (6, 8))):
        end = body[wrist]
        near = min(hands, key=lambda h: math.hypot((h[0] - end[0]) * view.square, h[1] - end[1]), default=None)
        if end[2] > .15 and near is not None and math.hypot((near[0] - end[0]) * view.square, near[1] - end[1]) < reach:
            hands[:] = [h for h in hands if h is not near]
            _give(found, k, near, near[2])
        elif end[2] > .5:
            arm = .35 * (end[:2] - body[elbow, :2]) if body[elbow, 2] > .3 else np.zeros(2)
            _give(found, k, np.array([*(end[:2] + arm), end[2], *(end[:2] + 1.5 * arm)]), .7 * end[2])


def _give(found, k, hand, sure):
    found["hands"][k], found["hands_sure"] = hand, max(found["hands_sure"], float(sure))


def _loose(view, everybody, hands):
    """A hand held up to the camera hides its arm. It belongs to the nearest head, on the side where it is."""
    for hand in hands:
        def away(found, hand=hand):
            return math.hypot(*_beside(view, found, hand)[2:])

        found = min(everybody, key=away, default=None)
        if found is not None and away(found) < 3:
            k = int(_beside(view, found, hand)[2] > 0)
            if found["hands"][k] is None:
                _give(found, k, hand, .7 * hand[2])


class Crowd:
    """Keeps a name for everybody between pictures. No clock and no process of its own."""

    def __init__(self, calibration, roll_gain=1., serial=0):
        self.calibration, self.roll_gain = calibration, roll_gain
        self.tracks, self.serial, self.last = {}, serial, None
        self.picture, self.told, self.small = NOTHING, (), ()  # what ``Watching`` publishes, each in one go: the writer reads it from its own thread

    def see(self, at, pose, seen, now=None):
        """One answer of the worker about a picture taken at ``at`` with the head at ``pose``. Returns who is about."""
        pose, spin = (pose[0] * self.roll_gain, *pose[1:]), 0.
        if self.last is not None and at > self.last[0]:
            spin = float(np.abs(np.subtract(pose[:3], self.last[1][:3])).max()) / max(at - self.last[0], .02)
        self.last = at, pose
        self.tracks = {ident: track for ident, track in self.tracks.items() if at - track.person.seen_at < FORGET_S}
        view = View(self.calibration, pose)
        found = [one for one in sightings(view, seen) if not self._on_screen(at, one)]
        # Two who cross are told apart by where they were heading, and somebody who stops or turns is still the same.
        names = one_to_one(((apart(track.expected(at), place), apart(track.place.x, place)), ident, i)
                           for ident, track in self.tracks.items() for i, one in enumerate(found) for place in (_place(track.whole(view, at, one)),))
        for i, one in enumerate(found):
            if i not in names:
                self.serial += 1
                names[i] = f"p{self.serial}"
                self.tracks[names[i]] = _Track(names[i], at)
            self.tracks[names[i]].see(at, at if now is None else now, one, view, spin)
        return self.people()

    def _on_screen(self, at, one):
        """Whether this is a face that is known to be on a screen, large enough for once to be seen without a closer look."""
        small = one["box"] is not None and one["body"] is None and one["box"][2] - one["box"][0] < SMALL
        return small and any(s.times > 1 and at - s.at < SCREEN_S and math.dist(s[:2], _place(one)[:2]) < SCREEN_DEG for s in self.small)

    def look_closer(self, at, pose, faces):
        """Small faces of one part of the picture. Not those of somebody in the room, of whom a part may look like one, as a fist does."""
        view, here = View(self.calibration, (pose[0] * self.roll_gain, *pose[1:])), [p for p in self.people() if at - p.seen_at < FRESH_S]
        theirs = [box for p in here for box in (p.head, *p.hands) if box]
        known = [s for s in self.small if at - s.at < SCREEN_S]
        for x0, y0, x1, y1, _ in faces:
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            if x1 - x0 > SMALL or any(a < x < c and b < y < d for a, b, c, d in theirs):
                continue
            there = _somebody(view, np.array([x, y]), 1.)
            place = there["bearing"], there["elevation"]
            same = min(known, key=lambda s: math.dist(s[:2], place), default=None)
            same = same if same is not None and math.dist(same[:2], place) < SCREEN_DEG else None
            if same is None or at > same.at:  # the parts overlap, and one face may be in two of them
                known = [s for s in known if s is not same] + [Small(*place, same.since if same else at, at, same.times + 1 if same else 1)]
        self.small = tuple(known)

    def people(self):
        return tuple(sorted((track.person for track in self.tracks.values()), key=lambda p: p.distance))

    def events(self):
        return tuple(sorted(event for track in self.tracks.values() for event in track.events.values()))

    def lose(self):
        """Nobody is in sight for now. Who comes back soon keeps the name, but no gesture goes on."""
        self.picture, self.told, self.small = NOTHING, (), ()
        for track in self.tracks.values():
            track.events.clear()


def apart(place, other):
    """Degrees between two places, each as bearing, elevation and distance, and more for the wrong size."""
    turn = (other[0] - place[0] + 180) % 360 - 180
    return math.hypot(turn, other[1] - place[1]) + 6 * abs(math.log(max(other[2], .05) / max(place[2], .05)))


def one_to_one(far):
    """Who is who among (degrees apart, name, row), the closest first, as {row: name}. Two in one picture are never one.

    ``degrees apart`` may be several ways to measure it. The first decides between two, and any one has to be under ``SAME_DEG``.
    """
    found = {}
    for ways, name, row in sorted(far):
        if min(ways) < SAME_DEG and row not in found and name not in found.values():
            found[row] = name
    return found


def best_engine():
    """The command that starts the worker which sees most on this machine."""
    worker = str(CHECKOUT_ROOT / "src/loopy/perception/watching_worker.py")
    network = fetched()
    if network is None:
        LOG.warning("Loopy cannot tell who looks into her eyes: run python -m loopy.perception.contact fetch")
    gaze = [] if network is None else ["--contact", str(network)]
    if sys.platform == "darwin" and importlib.util.find_spec("Vision") is not None:
        return [sys.executable, "-I", "-u", worker, "--vision", *gaze] + ["--things"] * (os.environ.get("LOOPY_THINGS") == "vision")
    python = os.environ.get("REACHY_FACE_PYTHON", str(CHECKOUT_ROOT / ".venv-face/bin/python"))
    return [python, "-I", "-u", worker, "--mediapipe", *gaze]


class Watching:
    """Runs the worker and keeps the latest facts. See the module's description."""

    READY_S, ANSWER_S = 30., 1.
    APART_S = .04  # of a camera at 30 pictures a second, every other one is plenty and half the work

    def __init__(self, calibration=None, *, roll_gain=ROLL_GAIN, fixed=False, curious=False, command=None, clock=time.monotonic):
        """``fixed`` is a camera that stands on the desk instead of moving with Loopy's head."""
        focal = MEASURED_FOCAL_720P
        self.calibration = calibration or Calibration([[focal[0], 0, 640], [0, focal[1], 360], [0, 0, 1]], None, 1280, 720)
        self.command, self.clock = command or best_engine(), clock
        self.fixed, self.process, self.thread = fixed, None, None
        self.crowd = Crowd(self.calibration, roll_gain)  # everything remembered. ``forget`` puts another in its place
        self.curios = Curios(self.calibration, View) if curious else None  # and of the room
        self.offered = self.done = None  # the newest picture, and the one looked at last
        self.taken, self.since, self.ready, self.closing = -math.inf, -math.inf, threading.Event(), False
        self.exposed, self.sequence = -math.inf, None  # of the newest picture
        self.late, self.took = 0., deque(maxlen=150)
        self.frames = self.failures = 0
        self.engine = self.fault = None
        self.closer = False  # whether somebody may be there on a screen. Each part costs five milliseconds more a picture

    def start(self):
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, name="watching", daemon=True)
            self.thread.start()

    def close(self):
        self.closing = True
        self.ready.set()
        if self.thread is not None:
            self.thread.join(2.5)

    def offer_frame(self, frame, *, received_at, sequence=None, pose=None, taken_at=None):
        """Latest only, and each picture once. ``pose`` is where the head was at the exposure: roll, pitch, yaw, body, two antennas, x, y, z.

        Without it the head is taken to look straight ahead and level, and its own moves pass for the person's.
        """
        taken_at = received_at if taken_at is None else taken_at
        if received_at - self.taken < self.APART_S or taken_at < self.since or taken_at <= self.exposed or sequence is not None and sequence == self.sequence:
            return
        self.taken, self.exposed, self.sequence = received_at, taken_at, sequence
        self.offered = frame, received_at, taken_at, np.zeros(9) if pose is None or self.fixed else tuple(pose), self.crowd
        self.ready.set()

    def forget(self, now):
        """A picture being looked at right now still belongs to the crowd that is let go here, and goes with it."""
        self.since, self.offered = now, None
        self.crowd = Crowd(self.calibration, self.crowd.roll_gain, self.crowd.serial)
        self.moved()

    def moved(self):
        """Loopy stands somewhere else, so the map of the room begins anew."""
        self.curios = self.curios and Curios(self.calibration, View)

    @property
    def picture(self):
        """Its number, when it was taken, the head's yaw then, and who was in it. Number 0 is no picture."""
        return self.crowd.picture

    def people(self, now=None):
        now = self.clock() if now is None else now
        return tuple(p for p in self.picture[3] if now - self.late - p.seen_at < FRESH_S)

    def on_screen(self, now=None):
        """Where people on a screen are. One picture alone may be mistaken."""
        now = self.clock() if now is None else now
        return tuple(s[:2] for s in self.crowd.small if s.times > 1 and now - self.late - s.at < SCREEN_S)

    def events(self, since):
        return tuple(e for e in self.crowd.told if e.noticed > since)

    def status(self):
        took = np.array(self.took) if self.took else np.zeros(1)
        return dict(engine=self.engine, frames=self.frames, people=len(self.people()), failures=self.failures, fault=self.fault,
                    latency_ms=round(float(np.median(took)) * 1000, 1), latency_p95_ms=round(float(np.percentile(took, 95)) * 1000, 1))

    def _run(self):
        wait = 1.
        while not self.closing:
            try:
                self._open()
                while not self.closing:
                    self._look()
                    wait = 1.
            except Exception as error:  # nobody is seen until the next worker is ready
                if self.closing:
                    break
                self.crowd.lose()
                self.fault, self.failures = f"{type(error).__name__}: {error}"[:200], self.failures + 1
                LOG.warning("Watching stopped (%s). Starting again in %.0f s", self.fault, wait)
            finally:
                self._kill()
            self._pause(wait)
            wait = min(60., 2 * wait)

    def _pause(self, seconds):
        until = time.monotonic() + seconds
        while not self.closing and time.monotonic() < until:
            time.sleep(.05)

    def _open(self):
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        os.set_blocking(self.process.stdin.fileno(), False)
        self.engine, self.fault = self._ask((), self.READY_S)["ready"], None

    def _look(self):
        if not self.ready.wait(.2):
            return
        self.ready.clear()
        offered = self.offered  # read once, and never taken away: the next one may arrive at any moment
        if offered is None or offered is self.done:
            return
        self.done = offered
        (frame, received, taken, pose, crowd), curios = offered, self.curios
        height, width = frame.shape[:2]
        part = self.frames % PARTS + 1 if self.closer else 0
        answer = self._ask((HEADER.pack(width, height, part), np.ascontiguousarray(frame)), self.ANSWER_S)
        self.late = received - taken  # the robot's pictures arrive 0.4 s after they were taken
        seen = crowd.see(taken, pose, answer, self.clock())
        if part:
            crowd.look_closer(taken, pose, answer.get("small", ()))
        self.frames += 1
        crowd.told, crowd.picture = crowd.events(), (self.frames, taken, float(pose[2]), seen)
        self.took.append(self.clock() - received)
        if curios is not None:
            curios.see(taken, frame, (pose[0] * crowd.roll_gain, *pose[1:]), seen, answer.get("things"))

    def _ask(self, parts, within):
        """Everything under one deadline, because a stalled worker neither reads nor answers."""
        into, out = self.process.stdin.fileno(), self.process.stdout.fileno()
        parts, answer, end = [memoryview(p).cast("B") for p in parts], b"", time.monotonic() + within
        while not answer.endswith(b"\n"):
            if self.closing or time.monotonic() > end:
                raise TimeoutError("the worker stalled")
            readable, writable, _ = select.select([out], [into] if parts else [], [], .2)
            if readable:
                piece = os.read(out, 1 << 16)
                if not piece:
                    raise EOFError("the worker died")
                answer += piece
            elif writable:
                parts[0] = parts[0][os.write(into, parts[0]):]
                parts = parts if len(parts[0]) else parts[1:]
        return json.loads(answer)

    def _kill(self):
        process, self.process = self.process, None
        if process is not None:
            process.kill()
            process.wait()
            process.stdin.close()
            process.stdout.close()
