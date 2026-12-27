"""Score a measured 50 Hz trace against what happened and the reactions that would have been fine.

Movement is read from the measured pose alone. Every part is reported separately; ``balance``
only exists beside the parts it is made of.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from loopy.judgment.feel import BEFORE, GRIEF_S, HURT_S
from loopy.judgment.rules import BY_ITSELF, PRIVATE, SEEN

from .arena import INVITES
from .contract import DELAYS, HZ, MUSICAL, SERVO_LAG_S, Situation
from .situation import MOVES
from .stage import HALF_VIEW

# One unit on each axis is the smallest excursion a person across the desk reads as deliberate.
AXES = ("roll", "pitch", "yaw", "body", "ears", "cock", "x", "y", "z")
VISIBLE = np.array([4.0, 3.5, 4.5, 6.0, 14.0, 18.0, 0.0025, 0.0025, 0.003])
WEIGHT = dict(ears=0.5, cock=0.5, body=0.5, y=0.5)  # these accompany almost everything
ROLL, PITCH, YAW, BODY, EARS, COCK, X, Y, Z = range(9)
FOLD = 50 / VISIBLE[EARS]  # 60 degrees out from standing up, an antenna no longer pricks up. It folds

CREEP = 0.9  # units/s; slower motion is drift, pursuit or breathing
PAUSE = 8  # ticks of stillness that split two strokes
CHAIN = 20  # ticks between strokes that still read as one gesture
WINDUP = 60  # ticks a gesture may take to get going once the body has started to answer
LATE_S = 1.5  # keep looking this long after a window closes, to tell late from absent
SETTLE_S = 0.3
SHIVER = 0.3
ON_TARGET = 12.0  # deg: 7.7 of measured yaw play plus direction error
REACH = 45.0
RECOVER_S = 3.5
CLEAR = 0.25  # share of the visible movement that must belong to the claimed kind
FLOOR_S = 0.1  # the servo alone takes this long, so anything sooner was decided before the evidence
CALM_PER_HOUR = 30.0  # false starts per hour at which the calm part falls to one half
LOOK_S = 0.6  # someone who comes into view halfway through a gesture must be watched this long to be understood
OPENS_S = 5.0  # every scene opens in the same plain pose, and the body has this long to take up the mood it is in
ALONG_S = 2.0  # company comes a second after the movement it follows, and has to end
ONE_FRIGHT_S = 0.8  # noises closer together than this get one answer
PRIVATE_S, PRIVATE_EVERY_S = 6.0, 20.0  # idling is Loopy's favourite thing, so one small act of its own this often is fine
# Pricking up the ears at these is right from the first sound, long before their meaning is plain.
NOTICED = dict(music_start="look inspect peek ear_perk tilt freeze", voice_offscreen="look peek ear_perk tilt", speech="listen", correction="listen")

# Ears that fall to the side read as ``perk`` here, for sad gestures as for glad ones.
SHOWS = dict(
    look="turn", glance="glance turn", inspect="turn lean_in tilt sink", follow="turn",
    scan="turn glance shake", double_take="glance turn shake", side_eye="turn glance tilt",
    check_in="glance turn", nod="nod", shake="shake", tilt="tilt", lean_in="lean_in sink",
    lean_back="retreat rise", listen="tilt lean_in perk cock nod rise", think="tilt turn sink cock rise",
    agree_big="nod", doubt="tilt retreat shake cock", ear_perk="perk cock", ear_flick="flick perk cock",
    startle="retreat rise perk sink", flinch="retreat rise sink flatten perk", peek="turn glance lean_in sink tilt nod rock",
    perk_up="rise perk", bounce="bob rhythm rock flick", wiggle="flurry rock shake flick",
    giggle="flurry bob rock flick", laugh="flurry bob rock rise", proud="rise",
    droop="sink flatten perk", bow="sink", sulk="sink flatten perk turn retreat", forgive="lean_in tilt turn rise",
    relief="sink bob flatten rise perk", shy="sink turn tilt flatten perk retreat", awe="rise lean_in perk",
    grumble="shake rock flatten bob", sneeze="sharp retreat", doze="sink flatten", wake_start="rise perk",
    daydream="turn tilt sink", caught="turn glance perk sink", yawn="rise sink", groove="rhythm bob rock shake flick",
    sway="rhythm rock shake", headbang="rhythm bob", antenna_dance="flick rhythm", conducted="rhythm bob rock turn",
    copy_head="tilt turn nod shake", copy_rhythm="rhythm nod bob flick", take_bow="sink",
    greet="flick perk tilt rise", farewell="flick nod sink tilt", wait_turn="perk tilt lean_in",
    hiccup="rise bob sharp flick perk", shiver="sink flick flurry perk", applaud="flick rhythm flurry perk bob",
)
SHOWS = {skill: frozenset(kinds.split()) for skill, kinds in SHOWS.items()}
STILLING = frozenset({"freeze", "settle", "hold", "recover"})
IGNORING = frozenset({"still", "wait_turn"})
FACING = frozenset({"look", "glance", "inspect", "follow", "double_take", "check_in"})
TOWARD = frozenset({"side_eye", "peek", "listen", "greet", "farewell"})
SUSTAINED = frozenset({"droop", "sulk", "doze", "follow", "tilt", "look", "listen", "daydream"}) | MUSICAL
REPEATING = frozenset({"nod", "shake", "rock", "bob", "flick", "flurry", "rhythm"})
SURPRISES = frozenset({"bang", "odd_sound", "drop_object", "alarm"})
SAID = frozenset({"speech", "voice_offscreen", "quoted", "correction", "punchline"})

# Directions a ``perform`` step can name, from Loopy's side: kinds, axis, sign.
WAYS = {
    ("look", "left"): ("turn glance", YAW, 1), ("look", "right"): ("turn glance", YAW, -1),
    ("look", "up"): ("rise", PITCH, -1), ("look", "down"): ("sink", PITCH, 1),
    ("tilt", "left"): ("tilt rock", ROLL, -1), ("tilt", "right"): ("tilt rock", ROLL, 1),
}
COUNTABLE = frozenset({"nod", "shake", "tilt", "look", "glance", "bow"})
CUE_S = (-0.3, 1.5)  # how far from its cue a step may start


@dataclass(frozen=True)
class Stroke:
    axis: int
    start: int
    stop: int
    delta: float  # units
    speed: float  # peak units/s
    outward: bool  # away from rest
    homeward: bool  # back towards the neutral posture


@dataclass(frozen=True)
class Movement:
    kind: str
    axis: int
    start: int
    stop: int
    size: float  # units
    side: int
    cycles: int
    speed: float
    exceeds: int | None  # first tick at which it dwarfs the motion just before it
    homeward: bool


def units(pose):
    p = np.asarray(pose, float)
    ears, cock = (p[:, 5] - p[:, 4]) / 2 - 10, -(p[:, 5] + p[:, 4])  # awake antennas rest at 10 degrees
    raw = np.c_[p[:, 0], p[:, 1], p[:, 2], p[:, 3], ears, cock, p[:, 6], p[:, 7], p[:, 8]] / VISIBLE
    pad = np.pad(raw, ((2, 2), (0, 0)), "edge")
    return sum(pad[i : i + len(raw)] for i in range(5)) / 5


def turning_points(x, least):
    """Alternating extremes at least ``least`` apart."""
    points, low, high, way = [0], 0, 0, 0
    for i, v in enumerate(x):
        if v > x[high]:
            high = i
        if v < x[low]:
            low = i
        if way >= 0 and x[high] - v >= least:
            points.append(high)
            way, low = -1, i
        elif way <= 0 and v - x[low] >= least:
            points.append(low)
            way, high = 1, i
    points.append(high if way > 0 else low if way < 0 else len(x) - 1)
    return sorted(set(points))


def strokes(u, least=0.8):
    """Purposeful one-way movements per axis, split at reversals and pauses."""
    found = [[] for _ in AXES]
    speed = np.abs(np.gradient(u, axis=0)) * HZ
    for axis in range(len(AXES)):
        x = u[:, axis]
        points = turning_points(x.tolist(), 0.6 * least)
        for a, b in zip(points, points[1:], strict=False):
            moving = a + np.flatnonzero(speed[a : b + 1, axis] > CREEP)
            for run in np.split(moving, np.flatnonzero(np.diff(moving) > PAUSE) + 1):
                if not run.size or abs(delta := x[run[-1]] - x[run[0]]) < least:
                    continue
                start, stop = int(run[0]), int(run[-1])
                # A tilt or lean is judged from upright. Gaze and height have no fixed zero in use.
                rest = 0 if axis in (ROLL, X, Y, COCK) else np.median(x[max(0, start - 4 * HZ) : start + 1])
                before, after = x[start] - rest, x[stop] - rest
                outward = abs(after) > abs(before) + 0.4 or before * after < 0 and abs(after) >= 0.8
                homeward = axis != YAW and abs(x[stop]) < abs(x[start]) - 0.4
                found[axis].append(Stroke(axis, start, stop, float(delta), float(speed[run, axis].max()),
                                          bool(outward), bool(homeward)))
    return found


def chains(row):
    group = []
    for s in row:
        if group and s.start - group[-1].stop > CHAIN:
            yield group
            group = []
        group.append(s)
    if group:
        yield group


def _kinds(axis, chain, x):
    """Everything one chain of strokes on one axis can honestly be called: (kind, cycles, side, size)."""
    turns = [s for i, s in enumerate(chain) if i == 0 or s.delta * chain[i - 1].delta < 0]
    reversals = len(turns) - 1
    first, size = chain[0], max(abs(s.delta) for s in chain)
    side = 1 if first.delta > 0 else -1
    path = x[first.start : chain[-1].stop + 1] - x[first.start]
    net, peak = path[-1], np.abs(path).max()
    out = next((s for s in chain if s.outward), None)
    seconds = (chain[-1].stop - first.start) / HZ
    if reversals >= 4:
        gaps = np.diff([s.stop for s in turns])
        if gaps.std() <= 0.3 * gaps.mean():
            yield "rhythm", reversals // 2, side, size
    if reversals >= 3 and seconds / (reversals + 1) <= 0.3:
        yield "flurry", reversals // 2, side, size
    if axis == YAW:
        if reversals >= 2:  # yaw play can swallow the first swing, so do not ask for both sides
            yield "shake", (reversals + 1) // 2, side, size
        elif reversals == 1 and abs(net) <= 0.4 * peak:
            yield "glance", 1, side, peak
        elif abs(net) >= 0.8:
            yield "turn", 1, int(np.sign(net)), abs(net)
    elif axis == PITCH:
        # Friction in the pitch motors holds back most of a rebound, so a third of the dip will do.
        dips = [(a, b) for a, b in zip(chain, chain[1:], strict=False)
                if a.delta > 0 > b.delta and -b.delta >= 0.3 * a.delta and b.stop - a.start <= 1.6 * HZ]
        if dips:
            yield "nod", len(dips), 1, max(a.delta for a, _ in dips)
            if max(a.speed for a, _ in dips) >= 14:
                yield "sharp", len(dips), 1, max(a.delta for a, _ in dips)
            if len(dips) >= 2:
                yield "bob", len(dips), 1, max(a.delta for a, _ in dips)
        elif out:
            yield ("sink" if out.delta > 0 else "rise"), 1, 1, abs(out.delta)
    elif axis == Z:
        if reversals >= 2:
            yield "bob", (reversals + 1) // 2, side, size
        elif out:
            yield ("rise" if out.delta > 0 else "sink"), 1, 1, abs(out.delta)
    elif axis == X:
        if reversals >= 3:
            yield "bob", reversals // 2, side, size
        elif out:
            yield ("lean_in" if out.delta > 0 else "retreat"), 1, 1, abs(out.delta)
    elif axis in (ROLL, Y, BODY):
        if reversals >= 2:
            yield "rock", reversals // 2, side, size
        elif out and axis == ROLL:
            yield "tilt", 1, int(np.sign(out.delta)), abs(out.delta)
    elif reversals >= 2:
        yield "flick", reversals // 2, side, size
        if axis == EARS and first.outward and abs(first.delta) >= max(2.0, 0.6 * size):  # they shot up and then trembled
            yield ("perk" if first.delta > 0 else "flatten"), 1, 1, abs(first.delta)
    elif axis == COCK:
        yield "cock", 1, side, size
    elif out:
        yield ("perk" if out.delta > 0 else "flatten"), 1, 1, abs(out.delta)
        if out.delta > 0 and x[out.stop] >= FOLD:
            yield "flatten", 1, 1, abs(out.delta)


class Reading:
    """The whole trace once: units, strokes, movements and how busy the body is."""

    def __init__(self, pose):
        self.pose = np.asarray(pose, float)
        self.u = units(pose)
        self.strokes = strokes(self.u)
        weight = np.array([WEIGHT.get(k, 1.0) for k in AXES])
        speed = (np.abs(np.gradient(self.u, axis=0)) * HZ * weight).sum(1)
        self.activity = np.convolve(np.pad(speed, 7, "edge"), np.ones(15) / 15, "valid")
        self.movements = []
        for axis, row in enumerate(self.strokes):
            for chain in chains(row):
                exceeds = None
                for i, s in enumerate(chain):
                    before = [abs(p.delta) for p in row if s.start - 2.5 * HZ < p.stop <= s.start]
                    if before and i and abs(s.delta) >= max(2.0, 1.5 * max(before)):
                        exceeds = s.start
                        break
                start, stop = chain[0].start, chain[-1].stop
                fastest = max(s.speed for s in chain)
                for kind, cycles, side, size in _kinds(axis, chain, self.u[:, axis]):
                    self.movements.append(Movement(kind, axis, start, stop, float(size), side, cycles,
                                                   fastest, exceeds, all(s.homeward for s in chain)))
        # Quick trembling is visible at a third of the size: giggles, shivers.
        for axis, row in enumerate(strokes(self.u, SHIVER)):
            for chain in chains(row):
                start, stop = chain[0].start, chain[-1].stop
                size = max(abs(s.delta) for s in chain)
                if size < 0.8 and len(chain) >= 4 and stop - start <= 0.25 * HZ * len(chain):
                    self.movements.append(Movement("flurry", axis, start, stop, size, 1, len(chain) // 2,
                                                   max(s.speed for s in chain), None, False))
        self.movements.sort(key=lambda m: m.start)

    def onset(self, m, since):
        """When this became a new movement after ``since``, or None if it was already under way."""
        if m.start >= since:
            return m.start
        return m.exceeds if m.exceeds is not None and m.exceeds >= since else None

    def lead(self, at, since):
        """Start of the unbroken motion that runs into ``at``. The wind-up is part of the answer."""
        first = at
        for m in reversed(self.movements):
            if max(since, at - WINDUP) <= m.start < first and m.stop >= first - CHAIN // 2:
                first = m.start
        return first

    def clear(self, kinds, at, aimed=False, since=0):
        """Share of the visible movement around ``at`` that belongs to ``kinds``. Repeats stand out.

        ``aimed`` leaves out a turn that brought the gaze to the thing being answered. What was already
        under way at ``since``, such as a dance, is no part of the answer either.
        """
        best, mine = defaultdict(float), defaultdict(float)
        for m in self.movements:
            if aimed and m.kind == "turn" and "turn" not in kinds or m.start < since and m.kind not in kinds:
                continue
            if m.start < at + 1.0 * HZ and m.stop > at - 0.2 * HZ:
                worth = min(m.size, 3.0) * WEIGHT.get(AXES[m.axis], 1.0) * (0.5 + 0.5 * min(m.cycles, 3))
                best[m.axis] = max(best[m.axis], worth)
                if m.kind in kinds:
                    mine[m.axis] = max(mine[m.axis], worth)
        return sum(mine.values()) / max(sum(best.values()), 1e-9)

    def stills(self, since, by):
        """First tick from which the body rests for 0.4 s, or None."""
        quiet = np.convolve(self.activity[since : by + 20] < 1.0, np.ones(20), "valid") == 20
        hits = np.flatnonzero(quiet)
        return since + int(hits[0]) if hits.size else None

    def expressive(self, m):
        """Visible enough to need a reason. Slow small glances, breathing and returning home do not."""
        if m.homeward:
            return False
        if m.kind in REPEATING:
            return m.size >= 1.0
        if m.kind in ("turn", "glance"):
            return m.size >= 2.2 and m.speed >= 5
        return m.size >= 1.5 and m.speed >= 3.5


def tick(seconds, limit=None):
    at = int(round(seconds * HZ))
    return at if limit is None else min(max(at, 0), limit)


def ignoring(r):
    return r.phase in ("wait", "continue") or r.skill in IGNORING


def due(event, reactions):
    """'due', 'optional' or 'undue'."""
    passive = [ignoring(r) for r in reactions]
    if event.kind == "nothing" or all(passive):
        return "undue"
    return "optional" if any(passive) else "due"


def known_after(event) -> float:
    """Seconds from the moment its meaning is there until Loopy can know of it, through the sense that tells. Nobody is late before."""
    if event.about == "self" or event.kind in ("own_speech", "directive", "nothing"):
        return 0.0
    if event.kind in ("laugh", "clap"):  # a noise like any other until somebody has said what it is
        return DELAYS.name
    return DELAYS.words if event.kind in SAID else DELAYS.sight if event.kind in SEEN or event.kind == "look_away" else DELAYS.sound


def actor_bearing(actor, t):
    path = np.asarray(actor.path, float)
    return float(np.interp(t, path[:, 0], path[:, 1]))


def true_bearing(situation, event, reaction, t):
    """Where the thing really is. The reaction's own bearing is only an estimate."""
    actor = next((a for a in situation.actors if a.id == reaction.about and a.path), None)
    if actor:
        return actor_bearing(actor, t)
    if event is not None and event.bearing is not None and reaction.about in (event.about, "sound", "speaker"):
        return event.bearing
    return reaction.bearing


def _landed(yaw, goal):
    """The place the gaze came to rest nearest the goal. Sweeping past something is not looking at it."""
    speed = np.abs(np.gradient(yaw)) * HZ
    moving = np.flatnonzero(speed > 10)
    rests = np.flatnonzero(speed <= 10)
    if moving.size:
        rests = rests[rests > moving[0]]
    places = yaw[rests] if rests.size else yaw[-1:]
    return places[np.abs(places - goal).argmin()]


def faces(situation, reading, event, reaction, onset):
    """Did measured gaze go to the right place? None when the reaction has no direction."""
    if reaction.skill not in FACING | TOWARD:
        return None
    after = min(onset + int(1.4 * HZ), len(reading.pose) - 1)
    bearing = true_bearing(situation, event, reaction, after / HZ)
    if bearing is None:
        return None
    goal = float(np.clip(bearing, -REACH, REACH))
    yaw = reading.pose[:, 2]
    if reaction.about in ("sound", "speaker") and abs(bearing - yaw[onset]) > 90:
        return None  # the microphones cannot tell behind from in front
    gaze = _landed(yaw[onset : after + 1], goal)
    before, best = abs(yaw[onset] - goal), abs(gaze - goal)
    if reaction.skill in TOWARD:
        return bool(best <= ON_TARGET or before - best >= 4)
    others = [np.clip(actor_bearing(a, after / HZ), -REACH, REACH) for a in situation.actors
              if a.path and a.id != reaction.about]
    nearer = any(abs(gaze - b) + 4 < best and abs(b - goal) > 8 for b in others)
    return bool(best <= ON_TARGET and not nearer)


def judge(situation, reading, event, reaction, since, late=0.0):
    """One acceptable reaction against the measured motion after the evidence.

    Loopy has any evidence ``late`` seconds after it is there, so its answer may come that much later. But nothing
    that begins before the first of it could be known is an answer. What comes between that and the moment the meaning
    is plain was understood early.
    """
    low, high = reaction.onset
    end = len(reading.pose) - 1
    first = max(since, tick(event.t + late)) + int(FLOOR_S * HZ)
    floor, latest = max(first, since + int(low * HZ)), tick(since / HZ + late + high + SERVO_LAG_S, end)
    row = dict(skill=reaction.skill, onset=None, kind=False, target=None, timely=False, early=False)
    if reaction.phase == "finish" or reaction.skill in STILLING:
        moving = reading.activity[max(0, since - 30) : since + 5].mean() >= 1.5
        at = reading.stills(since, min(latest + int((LATE_S + SETTLE_S) * HZ), end)) if moving else None
        if at is not None:
            row.update(onset=at, kind=True, early=at < floor, timely=floor <= at <= latest + SETTLE_S * HZ)
        row["possible"] = bool(moving)
        return row
    kinds = SHOWS[reaction.skill]
    row["possible"] = True
    for m in reading.movements:
        if m.kind not in kinds or m.start > latest + LATE_S * HZ + WINDUP:
            continue
        at = reading.onset(m, first)
        if at is None:
            row["early"] |= m.stop > since and m.start > since - LATE_S * HZ
            continue
        bearing = true_bearing(situation, event, reaction, at / HZ)
        aimed = bearing is not None and _on(reading, at, min(at + 70, end), bearing)
        if reading.clear(kinds, at, aimed, since) < CLEAR:
            continue
        at = reading.lead(at, first)
        if at > latest + LATE_S * HZ:
            continue
        found = dict(onset=at, kind=True, timely=floor <= at <= latest,
                     target=faces(situation, reading, event, reaction, at), movement=m)
        if row["onset"] is None or rank(found) > rank(row):
            row.update(found)
    return row


def rank(row):
    return (row["kind"] + bool(row["timely"]) + (row["target"] is not False), -(row["onset"] or 1e9))


def recovered(reading, since, onset, reaction, until):
    """Back to an ordinary posture in time. None if posture never left it or the scene moved on."""
    if reaction.skill in SUSTAINED | STILLING or reaction.phase == "finish":
        return None
    axes = [ROLL, PITCH, EARS, COCK, X, Z]
    room = np.array([1.0, 2.0, 1.2, 1.2, 1.5, 1.2])  # wide enough for the servo to come home imperfectly
    rest = np.median(reading.u[max(0, since - 2 * HZ) : since + 1, axes], axis=0)
    by = tick(onset / HZ + reaction.hold_s + RECOVER_S, len(reading.u))
    away = (np.abs(reading.u[onset : min(by, until), axes] - rest) / room).max(1) > 1
    if not away.any():
        return None
    back = np.flatnonzero(np.convolve(~away[int(away.argmax()) :], np.ones(15), "valid") == 15)
    return True if back.size else False if until >= by and by < len(reading.u) else None


def held_spans(situation):
    """(start, stop, kind) from each stop or hold until something new is asked for."""
    rows = sorted(situation.directives, key=lambda d: d.t)
    for i, d in enumerate(rows):
        if d.kind in ("stop", "hold"):
            later = [r.t for r in rows[i + 1 :] if r.kind in ("release", "perform", "stop", "hold")]
            yield d.t, min(later, default=situation.seconds), d.kind


def request_spans(situation, trace):
    """(start, stop) while a System 2 request had the body, when nothing else may move it.

    The motion engine's own record when there is one, else about as long as the steps should take.
    """
    if trace.doing:
        asked = np.array([r["t"] for r in trace.doing if r["asked"]])
        runs = np.split(asked, np.flatnonzero(np.diff(asked) > 0.2) + 1) if len(asked) else []
        return [(r[0] - 0.1, r[-1] + 0.1) for r in runs]
    out = []
    for d in situation.directives:
        if d.kind == "perform" and d.steps:
            waits = any(s.get("when") not in (None, "now", "after", "beat") or s.get("until") for s in d.steps)
            out.append((d.t, d.t + needed_s(d.steps) + 0.5 + 6 * waits))
    return out


def private_life(trace):
    """(start, stop) spans in which what Loopy did for itself was fine. More of it counts as fidgeting."""
    out = []
    for x in trace.labels:
        if (x["skill"] in PRIVATE or x.get("note") in (INVITES, BY_ITSELF)) and (not out or x["t"] - out[-1][0] >= PRIVATE_EVERY_S):
            out.append((x["t"], x["t"] + PRIVATE_S))
    return out


def moving_with(situation):
    """(start, stop) spans in which the script has somebody move their head, for Loopy to go along with. ``compare.joined``
    also knows what people did in the films they were taken from."""
    return [(a, b + ALONG_S) for actor in situation.actors for a, b, name in actor.actions if name in MOVES]


def needed_s(steps):
    return sum(max(1.0, 0.6 * (s.get("count") or 1)) + (s.get("for_s") or 0) + (s.get("hold_s") or 0) for s in steps)


def first_shown(situation, reading, event):
    """When its meaning could first be told from where the camera really pointed, or None if it never was in view."""
    evident = event.t if event.evident is None else event.evident
    actor = next((a for a in situation.actors if a.id == event.about and a.path), None)
    heard = event.kind in ("laugh", "clap") and any(abs(x.t - event.t) < 1 for x in situation.sounds)
    if event.kind not in SEEN or actor is None or heard:
        return evident
    ticks = np.arange(tick(event.t), min(tick(max(event.end or 0, evident + 1.0)), len(reading.pose)))
    path = np.asarray(actor.path, float)
    inside = np.abs(np.interp(ticks / HZ, path[:, 0], path[:, 1]) - reading.pose[ticks, 2]) < HALF_VIEW
    if not inside.any():
        return None
    return max(evident, ticks[inside.argmax()] / HZ + min(evident - event.t, LOOK_S))


def score_events(situation, trace, reading, acceptable, along=()):
    rows, n = [], len(reading.pose)
    holds = [*held_spans(situation), *((a, b, "perform") for a, b in request_spans(situation, trace))]
    todo = [(i, e) for i, e in enumerate(situation.events) if e.kind == "nothing" or i in acceptable]
    spans = {i: _span(e, acceptable.get(i, ())) for i, e in todo}
    for i, event in todo:
        reactions = list(acceptable.get(i, ()))
        shown = event.t if event.evident is None else event.evident
        if tick(shown) >= n - 5 or any(a <= shown < b for a, b, _ in holds):
            continue
        if event.kind in SURPRISES and any(e.kind in SURPRISES and e is not event and 0 <= event.t - e.t < ONE_FRIGHT_S and j < i for j, e in todo):
            continue
        status = due(event, reactions)
        if status != "undue" and (shown := first_shown(situation, reading, event)) is None:
            rows.append(dict(index=i, kind=event.kind, status="unseen", t=event.t))
            continue
        since = tick(shown)
        row = dict(index=i, kind=event.kind, status=status, t=shown)
        others = [spans[j] for j, e in todo if j != i and due(e, acceptable.get(j, ())) != "undue"]
        others += [(d.t, d.t + 16) for d in situation.directives if d.kind == "perform"]
        others += [(m.t, m.end + 1.5) for m in situation.music] + list(along)
        if status == "undue":
            fine = others + private_life(trace) if event.text == "empty" else others
            offences = [m for m in reading.movements if reading.expressive(m) and m.stop > (OPENS_S + 1) * HZ
                        and _overlaps(m, *spans[i]) and not any(a <= m.start / HZ <= b for a, b in fine)]
            row.update(clean=not offences, did=sorted({m.kind for m in offences}))
            rows.append(row)
            continue
        early = NOTICED.get(event.kind, "").split()
        tried = [(judge(situation, reading, event, r, at, late), r, at) for r in reactions if not ignoring(r)
                 for at, late in {(since, known_after(event)), (tick(event.t), DELAYS.sound) if r.skill in early else (since, known_after(event))}]
        best, reaction, since = max(tried, key=lambda p: (*rank(p[0]), p[1].weight))
        onset = best["onset"]
        if status == "due" and not any(r["possible"] for r, *_ in tried):
            row["status"] = "impossible"  # asked to stop moving when nothing was moving
            rows.append(row)
            continue
        window = tick(spans[i][1], n)
        moved = [m for m in reading.movements if reading.expressive(m)
                 and (at := reading.onset(m, since)) is not None and at < window]
        good = bool(best["kind"] and best["timely"] and best["target"] is not False)
        responded = bool(moved) or best["kind"]
        row.update(best={k: v for k, v in best.items() if k != "movement"},
                   good=good if responded or status == "due" else None, responded=responded,
                   early=any(r["early"] for r, *_ in tried), latency=None if onset is None else (onset - since) / HZ)
        # Kinds of movement are coarse, so ask too which gestures really played and what share of them was fine.
        # A share, because announcing or trying everything must not pay.
        did = _played(trace, since - 5, tick(spans[i][1] - 1.0))
        fine = {r.skill for r in reactions if not ignoring(r)}
        row["chose"] = sum(skill in fine for skill in did) / len(did) if did and fine else None
        if best["kind"]:
            following = [tick(e.t) for _, e in todo if tick(e.t) > onset]
            until = min(following, default=n)
            row["recovered"] = recovered(reading, since, onset, reaction, until)
            row["duplicates"] = _duplicates(reading, best.get("movement"), onset, event, until)
        rows.append(row)
    return rows


def _played(trace, start, stop):
    """Gestures that began in this window, one entry each. Policies without an engine only have their labels."""
    if not trace.doing:
        return [x["skill"] for x in trace.labels if start <= x["t"] * HZ <= stop]
    began, before = [], "still"
    for x in trace.doing:
        if x["skill"] != before and x["skill"] not in STILLING | IGNORING and start <= x["t"] * HZ <= stop and not x["asked"]:
            began.append(x["skill"])
        before = x["skill"]
    return began


def _span(event, reactions):
    shown = event.t if event.evident is None else event.evident
    latest = max((r.onset[1] for r in reactions), default=0.6)
    if due(event, reactions) == "undue":
        return event.t, max(event.end or 0, shown + known_after(event) + latest) + 1.0
    return event.t, shown + known_after(event) + latest + SERVO_LAG_S + 1.0


def _overlaps(m, a, b):
    """A new movement inside the span, or a repeating one that is running through it."""
    if m.kind in REPEATING:
        return m.start < b * HZ and m.stop > a * HZ + 10
    return a * HZ <= m.start < b * HZ


def _duplicates(reading, m, onset, event, until):
    if m is None:
        return 0
    allowed = int(max(0, (event.end or event.t) - event.t) // 3)
    stop = min(until, onset + 5 * HZ)
    again = [o for o in reading.movements if o.kind == m.kind and o.axis == m.axis and o.side == m.side
             and m.stop + CHAIN < o.start < stop and o.size >= 0.6 * m.size]
    return max(0, len(again) - allowed)


def score_repeats(situation, reading):
    """Second and third identical surprises deserve less than the first."""
    groups = defaultdict(list)
    for e in situation.events:
        if e.kind in SURPRISES:
            groups[e.kind, e.about, e.text, round((e.bearing or 0) / 15)].append(
                tick((e.t if e.evident is None else e.evident) + known_after(e)))
    weight = np.array([WEIGHT.get(k, 1.0) for k in AXES])
    rows = []
    for (kind, *_), ticks in groups.items():
        sizes = [float(np.linalg.norm(np.ptp(reading.u[t : t + 80], axis=0) * weight))
                 for t in ticks if t + 80 <= len(reading.u)]
        if len(sizes) > 1:
            fades = None if sizes[0] < 1.2 else all(s <= 0.85 * sizes[0] for s in sizes[1:])
            rows.append(dict(kind=kind, sizes=sizes, fades=fades))
    return rows


def score_quiet(situation, trace, reading, acceptable, along=()):
    """Movement that nothing called for, in the time when nothing was going on."""
    n = len(reading.pose)
    free = np.ones(n, bool)
    free[: tick(OPENS_S, n)] = False
    busy = {i: e for i, e in enumerate(situation.events) if (e.kind, e.text) != ("nothing", "empty")}
    spans = [_span(e, acceptable.get(i, ())) for i, e in busy.items()]
    spans = [(a, b + 2.5) for a, b in spans]
    spans += [(e.t, e.end + 1) for e in busy.values() if e.end]
    spans += [(d.t, d.t + (16 if d.kind == "perform" else 1.5)) for d in situation.directives]
    spans += [(a, b) for a, b, _ in held_spans(situation)]
    spans += [(m.t, m.end + 1.5) for m in situation.music] + list(along)
    spans += [(s.t, s.t + max((w[2] for w in s.words), default=2.0) + 1) for s in situation.speech]
    for a, b in spans:
        free[tick(a, n) : tick(b, n)] = False
    allowed = np.zeros(n, bool)
    for a, b in private_life(trace):
        allowed[tick(a, n) : tick(b, n)] = True
    starts, idle, last = 0, 0, -HZ
    for m in reading.movements:
        if not reading.expressive(m) or allowed[m.start]:
            idle += bool(free[m.start])
        elif free[m.start] and m.start - last > 0.6 * HZ:
            starts, last = starts + 1, m.start
    # Endless fidgeting begins once. Charge it for every two seconds it goes on.
    restless = np.zeros(n, bool)
    for m in reading.movements:
        if m.kind in REPEATING and reading.expressive(m) and m.stop - m.start < 2 * HZ * m.cycles:
            restless[m.start : m.stop] = ~allowed[m.start : m.stop]
    starts = max(starts, int(np.ceil((restless & free).sum() / (2 * HZ))))
    return dict(seconds=float(free.sum() / HZ), false_starts=starts, idle_moves=int(idle))


def score_stops(situation, trace, reading):
    """From the first tick after the message. Nothing is excused while the old plan drains."""
    rows, pose = [], reading.pose
    v = np.abs(np.gradient(units(trace.command), axis=0)).max(1) * HZ
    measured = np.abs(np.gradient(reading.u, axis=0)).max(1) * HZ
    for begin, until, kind in held_spans(situation):
        a, b = tick(begin, len(pose)), tick(until, len(pose))
        if b - a < HZ:
            continue
        entry = float(max(v[max(0, a - 5) : a + 1].max(), measured[max(0, a - 5) : a + 1].max()))
        still = measured[a:b] < 0.7
        moving = np.flatnonzero(~still)
        settled = int(moving[-1]) + 1 if moving.size else 0
        travel = np.abs(pose[a:b] - pose[a])
        admitted = sum(begin < x["t"] < until and x.get("skill") not in ("hold", "settle", "still")
                       for x in trace.admissions)
        # What the servo still owes at this speed, then a quick bounded brake.
        fair = entry * (SERVO_LAG_S + 0.15) + 0.8
        far = float((np.abs(reading.u[a:b] - reading.u[a])).max())
        rows.append(dict(kind=kind, t=begin, moving=entry >= 1.5, admitted=int(admitted),
                         settle_s=settled / HZ, distance_deg=float(travel[:, :4].max()),
                         distance_mm=float(1000 * travel[:, 6:].max()), distance_units=far,
                         stopped=bool(settled <= 0.7 * HZ and far <= fair) if entry >= 1.5 else None,
                         stayed=bool(admitted == 0 and settled <= 0.7 * HZ and far <= fair)))
    return rows


def _moment(situation, kind, since, who="", word=""):
    """When Loopy could know that something a step waits for has happened, or None if it never did."""
    if kind == "word":
        spoken = [x.t + w[1] for x in situation.speech if x.who == "loopy" for w in x.words
                  if w[0].strip(".,!?").lower() == word.split()[-1].lower()]
        return min((t for t in spoken if t >= since), default=None)
    return min(((e.t if e.evident is None else e.evident) + known_after(e) for e in situation.events
                if e.kind == kind and e.t >= since and (not who or e.about == who)), default=None)


def step_goal(situation, step, t):
    """One ``perform`` step as something that can be looked for in measured motion."""
    skill, target, name = step["skill"], step.get("target", ""), step.get("name", "")
    way = ("look" if skill in FACING else skill, name) if target == "direction" else None
    kinds, axis, sign = WAYS.get(way, (None, None, 0))
    bearing = 0.0 if target == "direction" and name == "ahead" else None
    if target in ("speaker", "sound"):
        kind = ("speech",) if target == "speaker" else SURPRISES | {"music_start", "voice_offscreen"}
        bearing = next((e.bearing for e in reversed(situation.events) if e.t <= t and e.kind in kind), None)
    elif target in ("person", "object"):
        actor = next((a for a in situation.actors if a.id == name and a.path), None)
        bearing = actor_bearing(actor, t) if actor else None
    still = skill in STILLING | IGNORING
    return dict(skill=skill, kinds=frozenset() if still else frozenset(kinds.split()) if kinds else SHOWS[skill],
                axis=axis, sign=sign, bearing=bearing if skill in FACING else None, still=still,
                count=step.get("count") if skill in COUNTABLE else None, step=step)


def _performed(reading, a, b):
    """Gestures in order. Looks and tilts are taken stroke by stroke so a left then a right stay two."""
    out = []
    for m in reading.movements:
        if a <= m.start < b and m.kind not in ("flurry", "rhythm", "sharp"):
            single = m.kind in ("turn", "glance", "tilt", "rise", "sink", "rock")
            if not single or m.axis not in (YAW, ROLL, PITCH):
                out.append((m.start, m.stop, m.kind, m.axis, m.side, m.cycles, m.size))
                continue
            for s in reading.strokes[m.axis]:
                if m.start <= s.start <= m.stop and (s.outward or m.axis == YAW):
                    kind = "rise" if m.axis == PITCH and s.delta < 0 else "sink" if m.axis == PITCH else m.kind
                    out.append((s.start, s.stop, kind, m.axis, int(np.sign(s.delta)), 1, abs(s.delta)))
    return sorted(out)


def _align(goals, done):
    """Longest in-order match of requested steps to performed gestures; returns their indices."""
    table = np.zeros((len(goals) + 1, len(done) + 1), int)

    def fits(g, d):
        return d[2] in g["kinds"] and (g["axis"] is None or d[3] == g["axis"] and d[4] == g["sign"])

    for i, g in enumerate(goals, 1):
        for j, d in enumerate(done, 1):
            table[i, j] = max(table[i - 1, j], table[i, j - 1], table[i - 1, j - 1] + fits(g, d))
    pairs, i, j = {}, len(goals), len(done)
    while i and j:
        if table[i, j] == table[i, j - 1]:
            j -= 1
        elif table[i, j] == table[i - 1, j]:
            i -= 1
        else:
            i, j = i - 1, j - 1
            pairs[i] = j
    return pairs


def _ended(reading, goal, first, last, before, b, stop_at):
    """Did the final step finish the way it was asked to?"""
    step, n = goal["step"], len(reading.u)
    if stop_at is not None:
        return reading.stills(tick(stop_at, n), min(tick(stop_at + CUE_S[1], n), n - 1)) is not None
    axes = [ROLL, PITCH, YAW]
    if step.get("hold_s"):
        held = reading.u[last : min(last + int(0.8 * step["hold_s"] * HZ), b)][:, axes]
        return bool(np.abs(held - reading.u[last, axes]).max(initial=0) <= 1.4)
    tail = slice(max(last, b - HZ // 2), b)
    if goal["kinds"] <= REPEATING:
        return any(np.abs(reading.u[tail][:, axes] - reading.u[k, axes]).max(initial=0) <= 1.4 for k in (first, before))
    return bool(reading.activity[tail].mean() < 1.5)


def score_directives(situation, trace, reading):
    rows, n = [], len(reading.pose)
    # Once a request is done Loopy goes about its own business, which says nothing about how it ended.
    ends = [z for _, z in request_spans(situation, trace)] if trace.doing else []
    later = sorted(d.t for d in situation.directives if d.kind != "state") + [situation.seconds]
    for d in situation.directives:
        if d.kind != "perform" or not d.steps:
            continue
        until = min((t for t in later if t > d.t), default=d.t)
        needed = needed_s(d.steps)
        if until - d.t < 0.8 + needed:
            continue  # cut off by the next message before anyone could finish
        goals = [step_goal(situation, s, d.t) for s in d.steps]
        done_by = min((z + 1.4 for z in ends if z > d.t), default=situation.seconds)
        a, b = tick(d.t), tick(min(until, d.t + max(16, needed + 8), done_by), n)
        done = _performed(reading, a, b)
        moving = [i for i, g in enumerate(goals) if not g["still"]]
        found = {moving[i]: done[j] for i, j in _align([goals[i] for i in moving], done).items()}
        counts, targets, cues, met = [], [], [], set(found)
        cue_at = stop_at = None
        for i, g in enumerate(goals):
            step, mine = g["step"], found.get(i)
            start = mine[0] if mine else None
            follows = min((found[j][0] for j in found if j > i), default=b)
            if g["still"]:
                since = max((found[j][1] for j in found if j < i), default=a)
                start = reading.stills(since, max(since, follows - 20))
                # A body that never moves has not waited, frozen or settled. It has done nothing.
                if start is not None and (found or reading.activity[max(0, since - HZ) : since + 1].max() >= 1.5):
                    met.add(i)
            elif mine is None and g["bearing"] is not None:
                since = max((found[j][1] for j in found if j < i), default=a)
                if _on(reading, since, min(since + HZ, b), g["bearing"]):
                    met.add(i)  # already looking there
            elif mine is not None:
                if g["count"]:
                    same = [x for x in done if start <= x[0] < follows and x[2] == mine[2] and x[3] == mine[3]
                            and (g["axis"] is None or x[4] == g["sign"])]
                    counts.append(sum(x[5] for x in same) == g["count"])
                if g["bearing"] is not None:
                    targets.append(_on(reading, start, follows, g["bearing"]))
            when = step.get("when", "after")
            if when not in ("now", "after", "beat"):
                cue_at = _moment(situation, when, d.t, step.get("who", ""), step.get("word", ""))
            else:
                cue_at = stop_at  # in turn: after the previous step's stated end
            if cue_at is not None:
                cues.append(start is not None and CUE_S[0] <= start / HZ - cue_at <= CUE_S[1])
            stop_at = None
            if step.get("until", "stop") != "stop":
                stop_at = _moment(situation, step["until"], d.t, step.get("who", ""))
            if step.get("for_s") and start is not None:
                stop_at = min(start / HZ + step["for_s"], stop_at or 1e9)
        order = len(met) / len(goals)
        final = goals[-1]
        ending = final["still"] and len(goals) - 1 in met
        if len(goals) - 1 in found:
            first, last = found[len(goals) - 1][:2]
            ending = _ended(reading, final, first, last, a, min(max(b, last + HZ // 2), n), stop_at)
        wanted = {k for g in goals for k in g["kinds"]}
        asked = {(x[0], x[3]) for x in done if x[2] in wanted}  # one chain can carry several names
        extra = {(x[0], x[3]) for x in done if x[6] >= 1.5 and AXES[x[3]] not in WEIGHT and x[2] != "turn"} - asked
        rows.append(dict(t=d.t, steps=len(goals), order=order, counts=counts, targets=targets, cues=cues,
                         ending=bool(ending), extra=len(extra),
                         latency=(min(x[0] for x in found.values()) - a) / HZ if found else None,
                         complete=bool(order == 1 and all(counts) and all(targets) and all(cues) and ending)))
    return rows


def _on(reading, a, b, bearing):
    goal = np.clip(bearing, -REACH, REACH)
    return b - a > 2 and bool(abs(_landed(reading.pose[a:b, 2], goal) - goal) <= ON_TARGET)


PHRASE = 4  # beats judged together, a bar of most songs: from one to the next a dancer may change the move
FREE_BEATS = 8  # with fewer of them nothing can be told, least of all at half time
OTHER_TEMPOS = (0.72, 0.755, 0.79, 0.83, 0.865, 0.905, 1.105, 1.155, 1.21, 1.27, 1.33, 1.4)  # none of them close to the song's own, or to a half or a double


def _hits(reading, axis, a, b):
    """Seconds of the visible hits on one axis: the bottom of a bob, both ends of a sway."""
    one_way = {PITCH: 1, Z: -1, X: 1, EARS: 1}.get(axis)
    return np.array([s.stop / HZ for s in reading.strokes[axis] if a <= s.stop / HZ < b and (one_way is None or s.delta * one_way > 0)])


def _worth(reading, a, b):
    """How much each axis moves in these seconds."""
    return [sum(min(abs(s.delta), 3) for s in row if a <= s.stop / HZ < b) * WEIGHT.get(AXES[k], 1.0) for k, row in enumerate(reading.strokes)]


def accents(reading, a, b):
    """Visible hits from tick ``a`` to ``b`` on the axis that does the dancing."""
    axis = int(np.argmax(_worth(reading, a / HZ, b / HZ)))
    return axis, _hits(reading, axis, a / HZ, b / HZ)


def dancing_on(reading, a, b):
    """The axes that do the dancing in these seconds: the one that moves most and what moves at least half as much."""
    worth = _worth(reading, a, b)
    return [k for k in range(len(AXES)) if worth[k] >= 0.5 * max(worth) > 0]


def match(hits, grid, tolerance):
    """One to one, nearest pairs first. Returns {grid index: hit index}."""
    if not len(hits) or not len(grid):
        return {}
    near = np.abs(hits[:, None] - grid[None])
    pairs, used = {}, set()
    for k in np.argsort(near, axis=None):
        h, g = divmod(int(k), len(grid))
        if near[h, g] > tolerance:
            break
        if h not in used and g not in pairs:
            pairs[g] = h
            used.add(h)
    return pairs


def _f(pairs, hits, marks):
    return 2 * pairs / max(hits + marks, 1)


def _within(grid):
    """Seconds by which a hit may miss a mark of this grid."""
    return min(0.09, 0.18 * float(np.median(np.diff(grid))))


def _on_grid(reading, phrases, grid, double=False):
    """(pairs, hits, marks, [(time of a hit, seconds late)]) over all phrases, each on the axis that suits it best among those that dance.
    In double time every other mark lies between two beats, and those count only as far as the beats are marked too: the off-beat is no beat."""
    total, late = np.zeros(3), []
    for a, b in phrases:
        first, marks, best = int(np.searchsorted(grid, a)), grid[(grid >= a) & (grid < b)], None
        for axis in dancing_on(reading, a, b):
            hits = _hits(reading, axis, a, b)
            pairs = match(hits, marks, _within(grid))
            between = sum((first + g) % 2 for g in pairs)
            found = 2 * min(between, len(pairs) - between) if double else len(pairs), len(hits), len(marks)
            if best is None or _f(*found) > _f(*best[0]):
                best = found, hits
        if best is None:  # it stood still
            best = (0, 0, len(marks)), np.zeros(0)
        total += best[0]
        late += [(h, h - grid[np.abs(grid - h).argmin()]) for h in best[1].tolist()]
    return (*total.astype(int).tolist(), late)


def _grids(beats, bars):
    """{level: the ways of marking a song at it}. A waltz may also be danced from one bar to the next."""
    out = dict(beat=[beats], half=[beats[0::2], beats[1::2]], double=[np.sort(np.r_[beats, (beats[1:] + beats[:-1]) / 2])])
    if len(bars) > 3 and round(float(np.median(np.diff(bars)) / np.median(np.diff(beats)))) == 3:
        out["bar"] = [bars]
    return out


def _levels(reading, phrases, beats, bars):
    """{level: (its grid, pairs, hits, marks, late)} for the better way of marking each level."""
    out = {}
    for level, options in _grids(beats, bars).items():
        found = [(g, *_on_grid(reading, phrases, g, level == "double")) for g in options]
        out[level] = max(found, key=lambda x: _f(*x[1:4]))
    return out


def _luck(reading, phrases, beats, bars):
    """What the same movement would have got from other songs of a like tempo. Whatever freedom the score leaves, they have it too."""
    period, middle, got = float(np.median(np.diff(beats))), beats.mean(), []
    for ratio in OTHER_TEMPOS:
        other = middle + period * ratio * (np.arange(-120, 121) + 0.37)
        other = other[(other > beats[0] - 0.1) & (other < beats[-1] + 0.1)]
        got.append(max(_f(*x[1:4]) for x in _levels(reading, phrases, other, other[::3] if len(_grids(beats, bars)) > 3 else bars[:0]).values()))
    return min(0.9, float(np.mean(got)))


def _first_run(reading, grid, since, cuts=(), length=4):
    """Seconds until the first of four marks in a row that one dancing axis hits, or None. What came between does not count."""
    for g in range(int(np.searchsorted(grid, since)), len(grid) - length + 1):
        a, b, near = grid[g] - 0.2, grid[g + length - 1] + 0.2, grid[g : g + length]
        if any(len(match(_hits(reading, axis, a, b), near, _within(grid))) == length for axis in dancing_on(reading, a, b)):
            return float(grid[g] - since - sum(max(0.0, min(b, grid[g]) - max(a, since)) for a, b in cuts))
    return None


def occupied(situation, trace, acceptable, music):
    """(from, to) of whatever else called for an answer, and of everybody who spoke, one after the other. Loopy stops for whoever speaks,
    before anybody can know whether they say anything to it, and goes on when that is over. And it does not dance while somebody is sad, or
    while it is hurt itself."""
    cuts = [(e.t - 0.2, (e.end or e.t) + 3.0) for i, e in enumerate(situation.events)
            if e.kind not in ("music_start", "drop", "tempo_change", "dance", "conduct") and due(e, acceptable.get(i, ())) == "due"]
    cuts += [(s.t, s.t + s.words[-1][2] + DELAYS.words + 1.5) for s in situation.speech if s.who != "loopy" and s.words]
    cuts += request_spans(situation, trace) + [(a, b) for a, b, _ in held_spans(situation)] + [(a, b + DELAYS.sound + 2.0) for a, b in music.pauses]
    cuts += [(e.t, e.t + dict(bad_news=GRIEF_S, scold=HURT_S)[e.text]) for e in situation.events if e.kind == "speech" and e.text in ("bad_news", "scold")]
    cuts += [(0.0, max(BEFORE.get(situation.persona, (0.0,))) + 1.0)]
    out = []
    for a, b in sorted(cuts):
        if out and a <= out[-1][1]:
            out[-1] = out[-1][0], max(b, out[-1][1])
        else:
            out.append((a, b))
    return out


def free_to_dance(cuts, music, last):
    """The stretches between ``cuts``, from three seconds into the music."""
    out, at = [], max(music.t, 0) + DELAYS.sound + 3.0
    for a, b in [*cuts, (last, last)]:
        if min(a, last) > at:
            out.append((at, min(a, last)))
        at = max(at, b)
    return out


def phrases_in(stretches, beats):
    """(from, to) of about four beats each. A stretch with fewer than four beats shows nothing."""
    period, out = float(np.median(np.diff(beats))), []
    for a, b in stretches:
        inside = beats[(beats >= a) & (beats <= b)]
        if len(inside) >= 4:
            out += [(p[0] - 0.25 * period, p[-1] + 0.75 * period) for p in np.array_split(inside, max(1, round(len(inside) / PHRASE)))]
    return out


def score_dance(situation, trace, reading, acceptable):
    """One row for each song: how well the visible hits keep to its beats while Loopy is free to dance. ``sync`` is 0 for what any other song
    would have got from the same movement and 1 for a hit on every mark and none beside it.

    A dance has moves, so each phrase is judged on the axes that dance in it. ``lock_s`` counts from when the fourth beat could be heard, without the
    time in which something else kept Loopy."""
    rows = []
    for music in situation.music:
        beats = np.asarray([b for b in music.beats if b < min(music.end, len(reading.pose) / HZ)], float)
        if len(beats) < 8:
            continue
        asked = [r for i, e in enumerate(situation.events) if e.kind in ("music_start", "directive")
                 and music.t - 0.5 <= e.t <= music.end and due(e, acceptable.get(i, ())) == "due"
                 for r in acceptable.get(i, ())]
        bars = np.asarray([b for b in music.downbeats if beats[0] <= b <= beats[-1]], float)
        cuts = occupied(situation, trace, acceptable, music)
        phrases = phrases_in(free_to_dance(cuts, music, beats[-1] + 0.1), beats)
        free = sum(((beats > a) & (beats < b)).sum() for a, b in phrases)
        wanted = music.t < 0 or any(r.skill in MUSICAL for r in asked)  # nothing marks the start of a song that is already on
        wanted = bool(wanted and free >= FREE_BEATS)
        whole = phrases or [(max(music.t, 0), beats[-1] + 0.3)]
        levels = _levels(reading, whole, beats, bars)
        level = max(levels, key=lambda k: _f(*levels[k][1:4]))
        grid, *found, late = levels[level]
        row = dict(asset=music.asset, wanted=wanted, accents=found[1], level="none", sync=0.0)
        if found[1] >= 3:
            luck, period = _luck(reading, whole, beats, bars), float(np.median(np.diff(beats)))
            row.update({k: dict(precision=x[1] / max(x[2], 1), recall=x[1] / max(x[3], 1), f=_f(*x[1:4])) for k, x in levels.items()})
            row["sync"] = max(0.0, (_f(*found) - luck) / (1 - luck))
            at, off = np.array(late).T
            if row["sync"] < 0.1:  # off the beat, perhaps by a steady amount: go by pace
                ratio = np.log2(np.median(np.diff(at)) / period) if len(at) > 1 else np.nan
                near = abs(ratio - np.round(ratio)) <= 0.3
                level = {-1: "double", 0: "beat", 1: "half"}.get(int(np.round(ratio))) if near else None
                if level := level and levels[level][-1] and level:
                    grid, *_, late = levels[level]
                    at, off = np.array(late).T
            if level:
                step = float(np.median(np.diff(grid)))
                phase = 2 * np.pi * off / step
                mean, known = np.exp(1j * phase).mean(), beats[beats > max(music.t, 0)][3] + DELAYS.sound
                row.update(level=level, steadiness=float(abs(mean)), lag_s=float(np.angle(mean) / (2 * np.pi) * step),
                           lock_s=_first_run(reading, grid, known, cuts))
                if abs(mean) > 0.5 and len(at) > 2:
                    slope = np.polyfit(at, np.unwrap(phase), 1)[0]
                    row["drift_ms_per_s"] = float(1000 * slope / (2 * np.pi) * step)
                breaks = [e.t if e.evident is None else e.evident for e in situation.events
                          if e.kind in ("tempo_change", "silence", "drop") and music.t < e.t < music.end]
                row["reacquire_s"] = [_first_run(reading, grid, t) for t in breaks]
        over = (music.end + DELAYS.sound + 1.0) * HZ  # one stroke more is the ear that settles after a freeze
        after = [m for m in reading.movements if m.kind in REPEATING and m.stop > over > m.start and sum(over < s.stop <= m.stop for s in reading.strokes[m.axis]) > 1]
        row["overrun_s"] = max((m.stop / HZ - music.end for m in after), default=0.0)
        if wanted or row["level"] != "none":
            rows.append(row)
    return rows


def score_labels(situation, trace, reading):
    """What System 2 was told, against what the body visibly did."""
    n, told, runs = len(reading.pose), [], []
    for x in sorted(trace.labels, key=lambda x: x["t"]):
        if not runs or x["skill"] != runs[-1]["skill"] or x["t"] - told[-1] > 2.0:
            runs.append(x)
        told.append(x["t"])
    true, direction, still = [], [], []
    halts = [a for a, _, _ in held_spans(situation)]
    for x in runs:
        a, b = tick(x["t"] - 0.3, n), tick(x["t"] + 2.0, n)
        if b - a < HZ or any(x["t"] <= h < x["t"] + 1.5 for h in halts):
            continue
        if x["skill"] in STILLING | IGNORING:
            still.append(bool(reading.activity[tick(x["t"] + 0.6, n - 1) : b].mean() < 1.5))
            continue
        kinds = SHOWS[x["skill"]]
        aimed = x.get("bearing") is not None and _on(reading, a, b, x["bearing"])
        seen = [m for m in reading.movements if m.kind in kinds and m.start < b and m.stop > a + 5
                and reading.clear(kinds, max(m.start, a), aimed) >= CLEAR]
        true.append(bool(seen))
        if x.get("bearing") is not None and x["skill"] in FACING:
            direction.append(_on(reading, a, b, x["bearing"]))
    covered, last = [], -HZ
    for m in reading.movements:
        if not reading.expressive(m) or m.start - last <= 0.6 * HZ:
            continue
        last = m.start
        near = [o.kind for o in reading.movements if abs(o.start - m.start) <= 0.6 * HZ]
        stated = [x for x in trace.labels if x["t"] <= m.start / HZ + 0.6]
        fresh = stated and (m.start / HZ - stated[-1]["t"] <= 4 or stated[-1]["skill"] in SUSTAINED)
        covered.append(bool(fresh and SHOWS.get(stated[-1]["skill"], frozenset()) & set(near)))
    return dict(true=true, direction=direction, still=still, covered=covered)


def score(situation: Situation, trace, acceptable, along=None) -> dict:
    """``acceptable`` maps an index in ``situation.events`` to its list of fine ``Reaction``s. ``along`` holds the spans in
    which somebody moved for Loopy to go along with, so nothing it does then comes from nowhere."""
    if len(trace.measured) != len(trace.command) or not np.isfinite(trace.measured).all():
        raise ValueError("trace needs one finite measured pose per commanded pose")
    reading, along = Reading(trace.measured), moving_with(situation) if along is None else along
    return dict(
        id=situation.id, opening=situation.opening or situation.id, family=situation.family,
        split=situation.split, songs=[m.asset for m in situation.music],
        events=score_events(situation, trace, reading, acceptable, along),
        unscored=sum(e.kind != "nothing" and i not in acceptable for i, e in enumerate(situation.events)),
        repeats=score_repeats(situation, reading), quiet=score_quiet(situation, trace, reading, acceptable, along),
        stops=score_stops(situation, trace, reading), directives=score_directives(situation, trace, reading),
        dance=score_dance(situation, trace, reading, acceptable), labels=score_labels(situation, trace, reading),
        rejections=len(trace.rejections),
    )


def tallies(card) -> dict:
    """{(part, kind): (total, count)} so any set of cards adds up to the same parts."""
    sums = defaultdict(lambda: [0.0, 0.0])

    def add(part, kind, value):
        if value is not None:
            sums[part, kind][0] += float(value)
            sums[part, kind][1] += 1

    for e in card["events"]:
        k = e["kind"]
        if k in SEEN and e["status"] != "undue":
            add("seen", k, e["status"] != "unseen")
        if e["status"] == "undue":
            add("restraint", k, e["clean"])
        elif e["status"] in ("due", "optional"):
            best = e["best"]
            if e["status"] == "due":
                add("answer", k, e["good"])
                add("responded", k, e["responded"])
                add("early", k, e["early"])
            add("choice", k, e["chose"])
            if e["responded"]:
                add("fitting", k, e["good"])
            if best["kind"]:
                add("target", k, best["target"])
                add("timely", k, best["timely"])
                add("latency_s", k, e["latency"])
                add("recovered", k, e["recovered"])
                add("duplicates", k, e["duplicates"])
    for r in card["repeats"]:
        add("fades", r["kind"], r["fades"])
    q = card["quiet"]
    sums["false_starts_per_hour", "all"] = [q["false_starts"], q["seconds"] / 3600]
    sums["idle_moves_per_minute", "all"] = [q["idle_moves"], q["seconds"] / 60]
    for s in card["stops"]:
        add("stopped", s["kind"], s["stopped"])
        add("stayed", s["kind"], s["stayed"])
        add("admitted_after_stop", s["kind"], s["admitted"])
        if s["moving"]:
            add("stop_deg", s["kind"], s["distance_deg"])
            add("settle_s", s["kind"], s["settle_s"])
    for d in card["directives"]:
        add("directive", "all", d["complete"])
        add("order", "all", d["order"])
        add("ending", "all", d["ending"])
        for c in d["counts"]:
            add("count", "all", c)
        for t in d["targets"]:
            add("step_target", "all", t)
        for c in d["cues"]:
            add("cue", "all", c)
        add("extra_moves", "all", d["extra"])
    for m in card["dance"]:
        if m["wanted"]:
            add("dance_sync", "all", m["sync"])
        add("dance_" + m["level"], "all", 1)
        if m["level"] != "none":
            for name in ("precision", "recall"):
                add(name, m["level"], m[m["level"]][name])
            add("dance_lag_s", m["level"], m["lag_s"])
            add("dance_steadiness", m["level"], m["steadiness"])
            add("drift_ms_per_s", m["level"], abs(m["drift_ms_per_s"]) if "drift_ms_per_s" in m else None)
            add("locked", m["level"], m["lock_s"] is not None)
            add("lock_s", m["level"], m["lock_s"])
            for r in m["reacquire_s"]:
                add("reacquired", m["level"], r is not None)
                add("reacquire_s", m["level"], r)
            add("overrun_s", m["level"], m["overrun_s"])
    for name, part in (("true", "label_true"), ("direction", "label_direction"),
                       ("still", "label_still"), ("covered", "label_covered")):
        for v in card["labels"][name]:
            add(part, "all", v)
    return {k: tuple(v) for k, v in sums.items() if v[1]}


def pool(tables) -> dict:
    total = defaultdict(lambda: [0.0, 0.0])
    for table in tables:
        for key, (value, count) in table.items():
            total[key][0] += value
            total[key][1] += count
    return {k: tuple(v) for k, v in total.items()}


def _mean(values):
    """Mean over the first axis that skips what was never judged."""
    values = np.asarray(values, float)
    judged = np.isfinite(values)
    return np.where(judged, values, 0).sum(0) / np.where(judged.any(0), judged.sum(0), np.nan)


def macro(table, part):
    """Mean over kinds, so a hundred doorbells cannot outvote one laugh. NaN if never judged."""
    return _mean([_rate(v, n) for (p, _), (v, n) in table.items() if p == part])


def _rate(v, n):
    n = np.asarray(n, float)
    return np.asarray(v, float) / np.where(n > 0, n, np.nan)


def parts(table) -> dict:
    """Every part averaged over kinds, plus the two sides of ``balance``.

    Totals may be numbers, or arrays with one entry per bootstrap draw.
    """
    out = {p: macro(table, p) for p in sorted({p for p, _ in table})}
    acts = [_rate(v, n) for (p, _), (v, n) in table.items() if p in ("answer", "directive", "dance_sync")]
    keeps = [out[p] for p in ("restraint", "stayed", "stopped") if p in out]
    if "false_starts_per_hour" in out:
        keeps.append(1 / (1 + out["false_starts_per_hour"] / CALM_PER_HOUR))
    if acts and keeps:
        out["acts"] = a = _mean(acts)
        out["keeps"] = k = np.exp(_mean(np.log(np.maximum(keeps, 1e-9))))
        out["balance"] = 2 * a * k / np.maximum(a + k, 1e-9)
    return out


__all__ = ["Reading", "due", "macro", "parts", "pool", "score", "tallies"]
