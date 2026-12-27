"""Riding along: somebody rolls about on their office chair, and Loopy, which stands on the desk, goes with them.

``Mirror`` keeps a ``Ride`` as ``mirror.ride`` and feeds it whatever it sees. ``MotionStream`` asks it for three things:

    rider(now).path(times)      where whoever glides will be, for the gaze and the torso under it
    rows(times, turning)        how the ride throws the rest of the body about, on top of that, with ears that trail behind
    clip(now, skill)            its head going round with somebody who spins, and the wobble after a whole turn

A glide is a whole person who moves smoothly, at one height and faster than anybody leans. Who gets up, walks or bobs along does
not glide. A spin shows in the shoulders first: they get narrow. Then the face goes to one side, is gone, and comes back on the
other. Pictures are .42 s old, so a glide is carried ahead by itself, less so once it slows down, and somebody who swings to and
fro is expected back where they have turned round before.

``news`` holds what the rules may answer, newest last: Ridden(at, who, what, count) with "glide" as a ride begins, "fro" when it has
become a game, "away" and "back" at the end of Loopy's reach, "round" as it is plain that they spin and "spin" after a whole turn.

Bearings are degrees in the room, positive to Loopy's left, and everything else is as in ``mirror``.
"""

from __future__ import annotations

import math
from collections import deque
from typing import NamedTuple

import numpy as np

HZ = 50
ROLL, PITCH, YAW, BODY, RIGHT, LEFT, X, Y, Z = range(9)

# What is a glide.
FIT_S, KNOWN_S, FORGET_S = .32, 1.2, 6.  # pictures that a speed is read from, and how long somebody has to be known first
REST_MPS, SETTLED_S = .07, .4  # slower than this for so long they are at rest
SLOW_MPS, FAST_MPS = .07, .18  # a glide is faster than the first, and plainly one from the second on
FIRST_M, AGAIN_M, LEANING_M = .19, .07, .18  # metres from where they sat until it is one, once it is known that the chair rolls, and more for a head that tilts along
CHAIR_S = 12.  # for how long after a glide the next is believed at once
LEAN_DEG = 6.
SWAY_MPS, RUSH_S = .3, 1.5  # nobody sways faster than this, so it also counts what they have gone at such a speed lately
POSE_S, NOD_S, OWN_S = .1, .03, (.55, .1)  # how late the pose of a picture may be, at worst and mostly, for whoever Loopy turns past seems to move, and when it moved that a picture can show
LEVEL_M, LEVEL = .05, .05  # how much a head may rise or sink, and more for the first metre it has come
BOB_M = .008  # and stray from a straight line. Who walks goes up and down by twice as much
FAR_M = 1.  # who is so near that the picture cuts their head is taken to be so far away
NEAR_M = 2.4  # nobody farther away than this rides with Loopy
STILL_S = 4.  # and a pause of this length does not end one
LOST_S = 2.  # and nobody else is company before somebody who rolls has been out of sight for so long
FADE_S = 1.  # a ride that has stopped lets go in this time, once the body has rocked back

# Looking ahead.
SERVO_S = .2  # the head is where it was sent this much later
COAST_S, LONGEST_S = 1.2, 1.1  # a chair slows down by itself, and nobody is carried on for longer without a picture
BRAKE = .9  # share of it that is believed when they get slower
FARTHEST_DEG = 20.  # and no guess goes farther than this
TRY_S = .6  # how far ahead both ways of looking ahead are tried, to see which has been right
TURN_M = .14  # they have turned back once they have come this far
SWING_S = .7, 3.  # from one turn to the next
ROLLING = .5  # from here on it counts as one
EDGE_DEG, INSIDE_DEG = 43., 36.  # as far as the gaze goes, and where somebody who had gone farther is back

# A spin.
NARROW, TURNED_DEG, BACK_DEG = .55, 22., 22.  # of the usual breadth of the shoulders, with the face so far aside, and still so far when it is back
DEEP, LOST_FACE_S = .4, .2  # it is a turn round, and not one to the table beside them, once they are this narrow or the face has been away for so long
SWUNG_DEG = 8., 30.  # or just turned so far, and with shoulders that are out of the picture or follow later
GONE_S, SPIN_S = (.15, 4.), 5.  # the face is hidden for so long, and all of it takes no longer than this
AGAIN_S = 1.  # the last part of a turn is not the beginning of the next
SAME_DEG = 20.  # whoever comes round so far from where they were is somebody else
SPIN_DPS = 170., 190., 280.  # the slowest, the usual and the quickest once it is under way
FRO = 3, 4  # turns after which it is a game, and how many more are worth another word

# What it does to the body, for each degree a second that Loopy turns or metre a second that they come closer.
LEAN, LEAN_MOST = .26, 11.
TRAIL, TRAIL_MOST = 1.15, 48.
STRETCH, BACK, MOST_M = .026, .024, .011
STRAYS_MPS = .06  # what a distance strays by itself
ROCK = 2 * math.pi * 1.2, .34  # how it rocks when it is thrown about: radians a second, and the share of damping
FLAP = 2 * math.pi * 1.0, .27
SWELL = 2 * math.pi * .55, .5
JOY, HOP_M = .11, .006  # larger with every turn, and a hop at each end
CRANE = dict(roll=9., y=.010, x=.010, z=.009, ear=52.)  # reaching after somebody at the end of the neck
CIRCLE = dict(turn=9., roll=16., pitch=8., ear=58.)  # going round with somebody who spins
DIZZY = dict(roll=14.)
ROLL_DPS = 46.  # as fast as a head can roll, so a wide circle takes its time
ROOM = dict(pitch=8., x=-.004)  # a head has most room to roll with the chin so far down, drawn back a little, over a neck that is straight


class Ridden(NamedTuple):
    at: float
    who: str
    what: str  # glide, fro, away, back, round or spin
    count: int = 1


def _bend(x, most):
    return most * np.tanh(x / most)


def _ease(u):
    u = np.clip(u, 0., 1.)
    return u * u * (3 - 2 * u)


def _drawn(t, *keys):
    """From nothing through (second, value) keys, without a jolt."""
    out, before = np.zeros(len(t)), (0., 0.)
    for key in keys:
        out += (key[1] - before[1]) * _ease((t - before[0]) / (key[0] - before[0]))
        before = key
    return out


def _thrown(rate, shape, seconds=1.6):
    """How something on a spring follows what drags at it, tick by tick: late, and past the middle when that stops."""
    omega, damping = shape
    t = np.arange(round(seconds * HZ)) / HZ
    quick = omega * math.sqrt(1 - damping**2)
    pull = np.exp(-damping * omega * t) * np.sin(quick * t)
    return np.convolve(rate, pull / pull.sum())[:len(rate)]


class Rider:
    """One person, as far as their chair is concerned."""

    def __init__(self, name=""):
        self.name = name
        self.rows = deque(maxlen=16)  # (when, bearing, distance, height) of the last pictures
        self.far, self.roll, self.broad = FAR_M, 0., 1.
        self.p = self.v = self.slows = self.near = 0.  # where, degrees a second, how that changes, and metres a second toward Loopy
        self.at = self.looked = -math.inf  # the last picture of their head, and of their face
        self.since = self.still_since = self.seat = self.left = None  # ``left`` is when they last sat still, and where
        self.rushed = 0.  # metres they have gone lately at a speed at which nobody sways
        self.sure, self.maybe, self.count = 0., False, 0  # how surely they glide now, whether that has yet to prove true, and how often they have turned back in this ride
        self.glided_at = -math.inf
        self.ends, self.way, self.turn = deque(maxlen=4), 0, None
        self.tried, self.missed = deque(maxlen=12), [4., 4.]
        self.beyond_at, self.beyond = None, False
        self.spin, self.round_told = None, False  # [side, since when, where they were then in degrees round, degrees a second, when the face was last seen]
        self.spun_at, self.yaws = -math.inf, deque(maxlen=12)

    # What arrives.

    def look(self, look):
        """One ``mirror.Look`` at them: how far away, how the head is held, how broad the shoulders are."""
        if math.isfinite(look.distance):
            self.far += .5 * (look.distance - self.far)
        self.roll += .5 * (look.roll - self.roll)
        self.looked = look.at
        return self._turning(look)

    def see(self, at, bearing, elevation, own=(0., 0., 0.)):
        """Where their head was in one picture. ``own`` is how fast Loopy's own head turned and nodded meanwhile, in degrees a second, and how
        many metres it rose or sank. Returns "glide" or "fro" when that begins now."""
        if at <= self.at:
            return None
        if self.rows and at - self.at > FORGET_S:
            self.__init__(self.name)
        gap, self.at = min(at - self.at, .2), at
        self.since = self.since or at
        self.rows.append((at, bearing, self.far, self.far * math.sin(math.radians(elevation))))
        lately = np.array([row for row in self.rows if row[0] > at - FIT_S])
        if len(lately) < 3:
            self.p = bearing
            return None
        self._fit(lately)
        self._try()
        turns, nods, rises = own
        return self._judge(gap, math.radians(POSE_S * turns) * self.far, math.radians(NOD_S * nods) * self.far + .4 * rises)

    def _fit(self, lately):
        t = lately[:, 0] - self.at
        (self.v, middle), (last, _) = np.polyfit(t, lately[:, 1], 1), np.polyfit(t[-3:], lately[-3:, 1], 1)
        self.slows = (last - self.v) / max(1e-3, t[-3:].mean() - t.mean()) if len(t) > 3 else 0.
        self.v, self.p = last, .5 * (middle + lately[-1, 1])
        wide = np.array([(row[0] - self.at, row[2]) for row in self.rows if row[0] > self.at - 1.5 * FIT_S])
        self.near = -float(np.polyfit(*wide.T, 1)[0])

    def _judge(self, gap, seeming, bobbing):
        """Whether that is a glide. ``seeming`` is how many metres of it may be Loopy's own turning, and ``bobbing`` how many up and down."""
        at, bearing, far, height = self.rows[-1]
        across = math.radians(self.v) * far
        speed = math.hypot(across, .7 * self.near)
        self.still_since = None if speed > REST_MPS else self.still_since or at
        resting, news = self.still_since is not None and at - self.still_since > SETTLED_S, None
        self.sure = max(0., self.sure - gap / FADE_S)
        if resting:
            news = self._believe(at, height)  # whoever walks away does not stop in front of Loopy, as tall as they sat
            self.seat, self.left = (bearing, far, height, self.roll), (at, bearing)
        if self.seat is None or at - self.since < KNOWN_S or far > NEAR_M:
            return news
        aside = math.radians(bearing - self.seat[0]) * far
        self.rushed = self.rushed * math.exp(-gap / RUSH_S) + gap * abs(across) * (abs(across) > SWAY_MPS)
        gone = max(math.hypot(aside, .7 * (far - self.seat[1])), self.rushed)
        known = at - self.glided_at < CHAIR_S
        leans = (self.roll - self.seat[3]) * -math.copysign(1., aside) > LEAN_DEG
        level = abs(height - self.seat[2]) < (LEVEL_M + LEVEL * min(gone, 1.)) * (2.5 if known else 1.)
        smooth = known or self._strays() < BOB_M + bobbing
        need = seeming + (AGAIN_M if known else FIRST_M + LEANING_M * leans)
        if level and smooth:
            much = min(1., max(0., (gone - .4 * need) / (.6 * need))) * min(1., max(0., (speed - SLOW_MPS) / (FAST_MPS - SLOW_MPS)))
            self.sure = max(self.sure, much)
        elif not known:
            self.sure, self.maybe = 0., False
        if self.sure > ROLLING and level and speed > SLOW_MPS and gone > need:
            self.maybe = True
            self.glided_at = at if known else self.glided_at
        turned = self._turned_back(at, bearing) if smooth and level else None
        return news or turned and self._believe(at, height) or (turned if turned == "fro" else None)

    def _believe(self, at, height):
        """What may have been a glide was one, now that they have stopped or turned back at the height at which they sat."""
        if not self.maybe or abs(height - self.seat[2]) > 2 * LEVEL_M:
            self.maybe = False
            return None
        self.maybe, new, self.glided_at = False, at - self.glided_at > CHAIR_S, at
        self.count = min(self.count, 1) if new else self.count
        return "glide" if new else None

    def _strays(self):
        """How far the height of the head strays from a straight line, in metres."""
        rows = np.array([(row[0] - self.at, row[3]) for row in self.rows if row[0] > self.at - .65])
        if len(rows) < 5:
            return math.inf
        return float(np.std(rows[:, 1] - np.polyval(np.polyfit(*rows.T, 1), rows[:, 0])))

    def _turned_back(self, at, bearing):
        if self.turn is None or self.way * (bearing - self.turn[1]) >= 0:
            self.turn = at, bearing
            self.way = self.way or int(math.copysign(1, self.v)) * (abs(self.v) > 5.)
        elif math.radians(abs(bearing - self.turn[1])) * self.far > TURN_M:
            self.ends.append(self.turn)
            self.way, self.turn = -self.way, (at, bearing)
            if self.maybe or at - self.glided_at < CHAIR_S:  # and otherwise they may have swayed
                self.count += 1
                return "fro" if self.count >= FRO[0] and (self.count - FRO[0]) % FRO[1] == 0 else "turned"
        return None

    # Where they will be.

    def _straight(self, times):
        ahead, slows = np.clip(times + SERVO_S - self.at, 0., LONGEST_S), BRAKE * self.slows if self.slows * self.v < 0 else 0.
        if slows:
            ahead = np.minimum(ahead, -self.v / slows)
        way = self.v * COAST_S * (1 - np.exp(-ahead / COAST_S)) + .5 * slows * ahead**2
        return self.p + np.clip(way, -FARTHEST_DEG, FARTHEST_DEG) * min(1., abs(self.v) / 5.)

    def _swinging(self, times):
        """Expects them back where they have turned round before, or None as long as nobody could say."""
        if not self.ends or self.at - self.ends[-1][0] > SWING_S[1] + 1.:
            return None
        last, other = self.ends[-1]
        if len(self.ends) > 1 and last - self.ends[-2][0] < 2 * SWING_S[1]:
            then, one = self.ends[-2]
        elif self.left is not None and last - self.left[0] > SETTLED_S:  # as far to the other side of where they sat
            then, one = 2 * self.left[0] - last, 2 * self.left[1] - other
        else:
            return None
        omega = math.pi / min(SWING_S[1], max(SWING_S[0], last - then))
        ahead, middle = np.clip(times + SERVO_S - self.at, 0., LONGEST_S), (one + other) / 2
        most = max(.625 * abs(one - other), abs(self.p - middle))
        return middle + np.clip((self.p - middle) * np.cos(omega * ahead) + self.v / omega * np.sin(omega * ahead), -most, most)

    def _try(self):
        """Both ways of looking ahead say where they will be a little later, and are held to it."""
        while self.tried and self.tried[0][0] <= self.at:
            when, *said = self.tried.popleft()
            for i, place in enumerate(said) if self.at - when < .15 else ():
                self.missed[i] += .2 * (min(abs(place - self.p), 20.) - self.missed[i])
        when = np.array([self.at + TRY_S - SERVO_S])
        straight, swinging = self._straight(when), self._swinging(when)
        self.tried.append((self.at + TRY_S, float(straight[0]), float((straight if swinging is None else swinging)[0])))

    def path(self, times):
        """Bearings at which the head should be sent at these times to be on them when it gets there."""
        straight, swinging = self._straight(times), self._swinging(times)
        if swinging is None:
            return straight
        trust = 1 / (1 + (self.missed[1] / max(.3, self.missed[0]))**4)
        return straight + trust * (swinging - straight)

    def weight(self, now):
        """0 to 1: how much Loopy goes along with this."""
        return float(_ease(self.sure / ROLLING) * (1 - _ease((now - self.at - 1.5) / 1.5)))

    def reach(self, now):
        """How much Loopy has to stretch after them, -1 to 1, positive to its left. They are past the end of its neck, or out of sight on that side."""
        if now - self.glided_at > CHAIR_S:
            return 0.
        there = float(self.path(np.array([now]))[0])
        beyond = (abs(there) - EDGE_DEG) / 10 if now - self.at < .9 else 1. if abs(there) > .7 * EDGE_DEG else 0.
        return math.copysign(min(1., max(0., beyond)) * float(1 - _ease((now - self.at - 3.) / 1.5)), there)

    # Round and round.

    def _turning(self, look):
        """Follow the shoulders and the face through a turn of the chair: "round" as it begins, and "spin" when they have come all the way."""
        slower, self.broad = self.broad, look.broad if math.isfinite(look.broad) else 1.
        broad = self.broad
        self.yaws.append((look.at, look.yaw))
        swung = look.yaw - next(yaw for at, yaw in self.yaws if at >= look.at - .35)
        if self.spin is not None:
            side, began, _, speed, last = self.spin
            hidden = look.at - last
            if look.at - began > SPIN_S:
                self.spin = None
            elif hidden > GONE_S[0] and look.yaw * side < -BACK_DEG:
                self.spin = None
                if speed or not look.broad > .8:  # otherwise they have looked at somebody else, and their shoulders never went along
                    self.spun_at = look.at
                    return "spin"
            elif broad > .8 and abs(look.yaw) < TURNED_DEG:  # it was only a look aside, or a quarter of a turn and back
                self.spin = None
            else:
                now, speed = self._turned(broad, look.yaw), speed or SPIN_DPS[1] * (broad < NARROW)
                if speed and now > self.spin[2] and look.at > last:
                    speed += .4 * (min(SPIN_DPS[2], max(SPIN_DPS[0], (now - self.spin[2]) / (look.at - last))) - speed)
                self.spin = [side, began, now, speed, look.at]
                return self._goes_round(broad < DEEP)
        elif look.at - self.spun_at > AGAIN_S:
            if broad < NARROW and broad < slower and (abs(look.yaw) > TURNED_DEG or abs(swung) > SWUNG_DEG[0]):
                self.spin = [math.copysign(1., look.yaw if abs(look.yaw) > TURNED_DEG else swung), look.at, self._turned(broad, look.yaw), SPIN_DPS[1], look.at]
                self.round_told = False
                return self._goes_round(broad < DEEP)
            elif swung * look.yaw > 0 and min(abs(look.yaw), 1.5 * abs(swung)) > SWUNG_DEG[1]:  # the shoulders are below the picture, or the head goes first
                self.spin, self.round_told = [math.copysign(1., look.yaw), look.at, 0., 0., look.at], False  # that may be a look aside, so nothing is made of it until they are round
        return None

    def _goes_round(self, surely):
        """"round", once in a turn, when that is what it is. Somebody who only turns to what is beside them stops before that."""
        if not surely or self.round_told or self.spin is None or not self.spin[3]:
            return None
        self.round_told = True
        return "round"

    @staticmethod
    def _turned(broad, yaw):
        """Degrees that the chair has turned. The face stays with Loopy for as long as it can, as a dancer's does."""
        return max(math.degrees(math.acos(min(1., max(-1., broad)))), abs(yaw))

    def round(self, now):
        """(side, degrees round by now, degrees a second), or None when they do not spin."""
        if self.spin is None or not self.spin[3]:
            return None
        side, _, place, speed, last = self.spin
        return side, min(place + speed * (now + SERVO_S - last), 360.), speed


class Ride:
    """Everybody's chair, and what the one it is with does to Loopy's body."""

    def __init__(self):
        self.riders: dict[str, Rider] = {}
        self.who = ""
        self.news: deque[Ridden] = deque(maxlen=16)
        self.told = 0  # how many of them there have been
        self.heads = deque(maxlen=48)  # (when, yaw, pitch, z) of Loopy's own head as it was sent, at each refresh
        self.pulled = deque([0.] * 80, maxlen=80)  # metres a second toward Loopy, on each of the last ticks
        self.watched_at, self.side = None, 1.  # and until when. The way it last went round with somebody

    # What arrives.

    def look(self, name, look):
        """One ``mirror.Look`` at somebody. A tracker that lost their face behind the chair may give them a new name when it comes round."""
        looked = self.riders[name].looked if name in self.riders else -math.inf
        turned = next((old for old, r in self.riders.items() if r.spin is not None and looked < r.spin[4] < look.at - GONE_S[0] and look.yaw * r.spin[0] < -BACK_DEG
                       and not abs(math.degrees(math.atan2(look.side, look.distance)) - r.p) > SAME_DEG), None)
        if turned not in (None, name):
            self.riders[name] = self.riders.pop(turned)
            self.riders[name].name = name
            self.who = name if self.who == turned else self.who
        rider = self.riders.setdefault(name, Rider(name))
        if what := rider.look(look):
            self._tell(look.at, name, what, self._spins(look.at, name) + (what == "spin"))

    def see(self, now, who, tracks, known, head=(0., 0., 0.)):
        """Where everybody in ``known`` is, by ``tracks`` as the gaze takes them. ``who`` is whom Loopy is with, "" for nobody, and
        ``head`` the yaw, pitch and z at which its own has just been sent."""
        self.heads.append((now, *head))
        for name in [name for name in self.riders if name not in known]:
            del self.riders[name]
        for name, rider in self.riders.items():
            if rider.spin is not None and now - rider.spin[4] > GONE_S[1]:
                rider.spin = None  # they have gone off with their back to Loopy
            if name in tracks:
                at, yaw, pitch = tracks[name]
                if what := rider.see(at, yaw, -pitch, self._own(at)):
                    self._tell(at, name, what, rider.count)
                if what := rider._goes_round(at - rider.looked > LOST_FACE_S):  # only their hair is to be seen
                    self._tell(at, name, what, self._spins(at, name))
        if not self._keeps(now, self.who):
            self.who = who

    def _own(self, at):
        """How fast Loopy's own head may have been turning and nodding as a picture was taken, and how far it rose or sank just before."""
        heads = np.array([row for row in self.heads if -OWN_S[0] < row[0] - at < OWN_S[1]])
        if len(heads) < 2:
            return 0., 0., 0.
        speed = abs(np.diff(heads[:, 1:3], axis=0)) / np.maximum(np.diff(heads[:, 0]), .02)[:, None]
        return *speed.max(axis=0).tolist(), float(np.ptp(heads[:, 3]))

    def _keeps(self, now, name):
        """Whether somebody is only overlooked because their chair has turned them round or taken them past the edge of the picture. Then
        nobody else takes their place for a moment."""
        rider = self.riders.get(name)
        return rider is not None and (rider.spin is not None or rider.at - rider.glided_at < 1. and now - rider.at < LOST_S)

    def _tell(self, at, who, what, count=1):
        """Only what somebody does that Loopy is with. The others may roll about as they like."""
        if who != self.who:
            return
        self.news.append(Ridden(at, who, what, count))
        self.told += 1

    def _spins(self, at, who):
        """Whole turns of theirs in the last moments."""
        return sum(n.what == "spin" and n.who == who and at - n.at < 9. for n in self.news)

    # What the body does.

    def rider(self, now):
        """Whoever glides just now and is with Loopy, or None."""
        rider = self.riders.get(self.who)
        return rider if rider is not None and (rider.weight(now) > 0 or rider.reach(now)) else None

    def rolls(self, now):
        """Whoever's chair is rolling or spinning, or was only just now, or ""."""
        lately = {n.who for n in self.news if n.what == "spin" and now - n.at < STILL_S}
        there = [name for name, rider in self.riders.items() if now - rider.glided_at < STILL_S or rider.spin is not None or name in lately]
        return self.who if self.who in there else next(iter(there), "")

    def watch(self, now):
        """Once every refresh: how fast they come closer, who has gone out of reach, and who is back."""
        rider = self.riders.get(self.who)
        speed = rider.near if rider is not None and now - rider.at < 1. else 0.
        ticks = 4 if self.watched_at is None else min(80, max(0, round((now - self.watched_at) * HZ)))
        self.pulled.extend([math.copysign(max(0., abs(speed) - STRAYS_MPS), speed)] * ticks)
        self.watched_at = now
        if rider is None:
            return
        far = abs(rider.reach(now)) > .4
        rider.beyond_at = (rider.beyond_at or now) if far else None
        if not rider.beyond and far and now - rider.beyond_at > .4:
            rider.beyond = True
            self._tell(now, rider.name, "away")
        elif rider.beyond and now - rider.at < .7 and abs(rider.p) < INSIDE_DEG:
            rider.beyond = False
            self._tell(now, rider.name, "back")
        elif rider.beyond and now - rider.at > 8.:
            rider.beyond = False

    def rows(self, times, turning):
        """(n, 9) offsets for evenly spaced times to come. ``turning`` is how fast Loopy's own gaze goes round, in degrees a second,
        for as many ticks before as it likes and up to the last of these times: what it feels is its own swing."""
        now, n, out = times[0], len(times), np.zeros((len(times), 9))
        rider = self.riders.get(self.who)
        if rider is None:
            return out
        if (share := rider.weight(now)) > 0:
            more = 1 + JOY * min(rider.count, 4)
            lean, trail = (_thrown(turning, shape)[-n:] for shape in (ROCK, FLAP))
            out[:, ROLL] = -_bend(more * LEAN * lean, LEAN_MOST)
            much = abs(out[:, ROLL]) / LEAN_MOST  # and as far as it leans the chin makes room for that
            out[:, PITCH], out[:, X] = .75 * ROOM["pitch"] * much, ROOM["x"] * much
            out[:, RIGHT] = out[:, LEFT] = -_bend(more * TRAIL * trail, TRAIL_MOST)
            out += self._pushed(times) + self._hops(rider, turning, n)
            out *= share
        if reach := rider.reach(now):
            side, much = math.copysign(1., reach), abs(reach)
            out[:, ROLL] = (1 - much) * out[:, ROLL] - reach * CRANE["roll"]
            out[:, [X, Z]] += much * np.array([CRANE["x"], CRANE["z"]])
            out[:, Y] += reach * CRANE["y"]
            out[:, LEFT if side > 0 else RIGHT] += reach * CRANE["ear"]
        return out

    def _pushed(self, times):
        """They come closer: it stretches up and draws back, with its ears laid out. They go: it leans after them."""
        out = np.zeros((len(times), 9))
        push = _thrown(np.r_[self.pulled, self.pulled[-1] * np.exp(-(times[1:] - times[0]) / .5)], SWELL)[-len(times):]
        out[:, X] = -_bend(BACK * push, MOST_M)
        out[:, Z] = _bend(STRETCH * np.where(push > 0, push, .3 * push), MOST_M)
        ears = _bend(85. * np.maximum(push, 0.), 40.)
        out[:, RIGHT], out[:, LEFT] = -ears, ears
        return out

    @staticmethod
    def _hops(rider, turning, n):
        """Once it is a game, the head dips through the middle of each swing and is highest where they turn."""
        out = np.zeros((n, 9))
        if rider.count > 1:
            much = np.minimum(1., abs(np.asarray(turning)) / 40.)
            usual = np.convolve(np.pad(much, 25, "edge"), np.ones(51) / 51, "valid")
            out[:, Z] = HOP_M * min(1., (rider.count - 1) / 3) * (usual - much)[-n:] * 1.6
        return out

    def clip(self, now, skill):
        """What "wiggle" and "recover" are while their chair takes them round and once it has, as rows on every tick. Otherwise None."""
        rider = self.riders.get(self.who)
        if skill == "wiggle" and rider is not None and (found := rider.round(now)):
            return self._round(*found)
        spun = next((n for n in reversed(self.news) if n.what == "spin" and now - n.at < 3.), None)
        return self._dizzy(spun.count) if skill == "recover" and spun else None

    def _round(self, side, place, speed):
        """It rolls its own head once round with them, to the same side and as fast as it can, with the ears flying."""
        self.side = side
        left = max(1.5, (360. - place) / speed + .4)
        t = np.arange(round((left + .25) * HZ) + 1) / HZ
        out, turn = np.zeros((len(t), 9)), 2 * math.pi * np.clip(t / left, 0., 1.)
        there = _ease(np.minimum(t / .25, (t[-1] - t) / .35))
        out[:, YAW] = out[:, BODY] = side * CIRCLE["turn"] * np.sin(turn)
        out[:, ROLL] = -side * min(CIRCLE["roll"], ROLL_DPS * left / 2 / math.pi) * np.sin(turn)
        out[:, PITCH], out[:, X] = there * (ROOM["pitch"] + CIRCLE["pitch"] * (1 - np.cos(turn)) / 2), ROOM["x"] * there
        out[:, RIGHT], out[:, LEFT] = -CIRCLE["ear"] * there, CIRCLE["ear"] * there
        return out

    def _dizzy(self, spins):
        """The wobble after a whole turn: circles that get smaller and so quicker, like those of a coin, one more for a second spin, with
        each ear hanging about by itself. Then it shakes itself clear."""
        rounds, turn, size = (1.5 if spins < 2 else 2.5), [0.], [0.]
        while turn[-1] < 2 * math.pi * rounds:  # and it comes to rest where it began
            size.append(DIZZY["roll"] * (1 - .55 * turn[-1] / (2 * math.pi * rounds)))
            turn.append(turn[-1] + ROLL_DPS / size[-1] / HZ)
        n, t = len(turn), np.arange(len(turn) + round(2. * HZ)) / HZ
        out, over = np.zeros((len(t), 9)), n / HZ
        turn, size = (np.r_[x, np.full(len(t) - n, x[-1])] for x in (np.minimum(turn, 2 * math.pi * rounds), size))
        hangs = _ease(t / .3) * _ease((over + .15 - t) / .35)
        out[:, ROLL], out[:, X] = -self.side * size * np.sin(turn), ROOM["x"] * hangs
        out[:, PITCH] = hangs * (ROOM["pitch"] - .3 * size * np.cos(turn))
        apart = _ease(t / .25) * _ease((over + .5 - t) / .5)
        out[:, RIGHT], out[:, LEFT] = (way * apart * (62. + 18. * np.sin(turn + late)) for way, late in ((-1, 0.), (1, 2.2)))
        out[:, YAW], out[:, BODY] = _drawn(t - over, (.4, 16.), (1., -18.), (1.5, 9.), (1.85, 0.)), _drawn(t - over, (.45, 6.), (1.05, -7.), (1.55, 3.), (1.9, 0.))
        flap = _drawn(t - over, (.4, 0.), (.7, 40.), (1., 0.), (1.25, 34.), (1.55, 0.))
        out[:, RIGHT], out[:, LEFT] = out[:, RIGHT] - flap, out[:, LEFT] + flap
        out[:, Z] = _drawn(t - over, (1., 0.), (1.5, .009), (1.95, 0.))
        return out
