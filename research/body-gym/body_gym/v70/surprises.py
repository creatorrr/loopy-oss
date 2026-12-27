"""Does the new body answer surprises better than the installed one? The rule was fixed before either had been played under it, and repaired once,
where two critics showed that it was wrong.

    python -m body_gym.v70.surprises play OUT --first 20000 --last 20060 --bodies v62,v62-voices,sensed,still,fidget --brains 3 --workers 8
    python -m body_gym.v70.surprises mark OUT
    python -m body_gym.v70.surprises film OUT/v62/NAME.npz FILM.mp4

What counts is the first loud noise of a series. Every body plays its scene with the noise and without it, with the same dice
and delays, and what it would have done anyway is taken away. ``mark`` reads the script for when and where the noise was, and
the measured pose. It asks no rule of v70's, no label and no decision. ``play`` keeps every scene and trace, so that marking
and filming need neither the GPU nor the scenes' files.

``--shouts glass`` puts breaking glass in place of the shouts, which v62 was taught. A body wired up wrongly shows there. ``--shouts dull`` puts
a quiet clock or fire there, all that the dev recordings have of noises that never matter. A body that starts at those too starts at everything.

Both bodies get what Play could give them: they wake calm and at home, know the moods that the voice model has names for, and nobody is painted
on the wall.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from functools import lru_cache, partial
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

from loopy.motion.body_policy import DEMEANOR

from . import play_v62, stage
from . import score as S
from .arena import AWAKE, Trace, run
from .baselines import GESTURES, Puppet, glimpse
from .contract import FIELDS, HZ, Event, Situation, situation
from .episodes import assets, named
from .episodes import play as play_heard
from .people import HEAD_M
from .plant import Plant
from .situation import generate
from .soundscape import render

# The rule -----------------------------------------------------------------------------------------

LOUD = frozenset({"bang", "alarm"})
AFTER, BY = 0.4, 1.5  # the answer has to start this long after the noise, in seconds
CALM_S = 5.5  # and be over by then. Every counted noise has this much scene left
ALIKE_S, ONE_S = 15.0, 0.8
AWAY, ON = 8.0, 12.0
SMALL = np.array([3.0, 3.0, 3.0, 3.0, 7.0, 7.0, 0.003, 0.003, 0.003])  # what v62's own startle test called visible
RULERS = dict(main=S.VISIBLE.copy(), small=SMALL)
AGAIN = frozenset({"rhythm", "bob", "rock", "shake", "nod", "flurry"})
POSTURE = [S.ROLL, S.PITCH, S.EARS, S.COCK, S.X, S.Z]
ROOM = np.array([1.0, 2.0, 1.2, 1.2, 1.5, 1.2])
USUAL = 10, 90  # percentiles of its posture without the noise, from 2 s before until ``CALM_S`` after. Back in there, and within ``ROOM``, is over
RIVALS = "v62", "v62-voices"  # and "still": a body that only pauses at a noise earns less than nothing, and nobody gains by that. The smallest lead counts
NEW = "rules", "sensed"  # ``rules`` is told by the script what it hears, so it is only for comparison
ENOUGH, SURELY = 15.0, 25.0  # the lead that passes, and the one that passes nine times in ten
STARTLE = dict(roll=4.3, x=-0.0043, right=-20.3)  # v62's own, the median of its release test


@contextmanager
def ruler(name):
    kept = S.VISIBLE
    S.VISIBLE = RULERS[name]
    try:
        yield
    finally:
        S.VISIBLE = kept


def alike(a, b):
    return a.kind == b.kind and a.text == b.text and abs((a.bearing or 0) - (b.bearing or 0)) < 8


def busy(s, music=True):
    """Spans in which not answering may be right: told to be still, carrying out a request, or talking. And music, where a dance hides an answer."""
    rows = sorted(s.directives, key=lambda d: d.t)
    for i, d in enumerate(rows):
        if d.kind in ("stop", "hold"):
            yield d.t - .5, min([r.t for r in rows[i + 1:] if r.kind in ("release", "perform", "stop", "hold")], default=s.seconds)
        elif d.kind == "perform" and d.steps:
            waits = any(x.get("when") not in (None, "now", "after", "beat") or x.get("until") for x in d.steps)
            yield d.t - .5, d.t + S.needed_s(d.steps) + .5 + 6 * waits
    for x in s.speech:
        if x.who == "loopy" and x.words:
            yield x.t - .5, x.t + x.words[-1][2] + .5
    for m in s.music if music else ():
        yield m.t - .5, m.end + 1.5


def counted(s, siblings=()):
    """[(event, later identical ones)] of ``s``. What an earlier sibling already showed, before the branches part, is not shown twice."""
    loud = [e for e in s.events if e.kind in LOUD]
    spans, out = list(busy(s)), []
    for e in loud:
        before = [o for o in loud if o is not e and 0 <= e.t - o.t and (o.t, id(o)) != (e.t, id(e))]
        if any(e.t - o.t < ONE_S or alike(o, e) and e.t - o.t < ALIKE_S for o in before if o.t < e.t):
            continue
        if not _has_room(s, e, spans) or _shown(s, e, siblings):
            continue
        out.append((e, [o for o in loud if o.t > e.t and o.t - e.t < ALIKE_S and alike(o, e)]))
    return out


def _has_room(s, e, spans):
    return 3 <= e.t <= s.seconds - CALM_S - 0.02 and not any(a <= e.t < b for a, b in spans)


def _shown(s, e, siblings):
    return any(e.t < s.diverge - 1e-6 and any(alike(o, e) and o.t == e.t for o in x.events) for x in siblings)


def without(s, e, later=()):
    """The same scene in which this noise, and its repeats, never happened. Nobody jumps at it either."""
    s, gone = copy.deepcopy(s), [e.t, *(o.t for o in later)]
    def at(t):
        return any(abs(t - g) < 0.02 for g in gone)
    s.sounds = [x for x in s.sounds if not at(x.t)]
    s.events = [x for x in s.events if not (x.kind in LOUD and at(x.t))]
    for a in s.actors:
        a.actions = [x for x in a.actions if not (x[2] == "startle" and any(-1.5 < x[0] - g < 0.6 for g in gone))]
    return s


def side(bearing):
    """Where the microphones put it: they cannot tell behind from in front, and the head turns 45 degrees at most."""
    b = (bearing + 180) % 360 - 180
    b = b if abs(b) <= 90 else np.sign(b) * (180 - abs(b))
    return float(np.clip(b, -45, 45))


def mark(s, pose, twin, e, name="main"):
    """dict of the four parts and the point for one noise. ``twin`` is what the same body did in the scene without it, and so what is usual for it."""
    pose = np.asarray(pose, float)
    with ruler(name):
        reading = S.Reading(pose)
    first, last = S.tick(e.t + AFTER), S.tick(e.t + BY)
    new = [(at, m) for m in reading.movements if (at := reading.onset(m, first)) is not None and at <= last and m.size >= 1 and m.speed >= 3.5]
    row = dict(t=e.t, kind=e.kind, seen=bool(new), fits=False, place=False, over=False, looked=False, start=None, size=0.0)
    a, b = S.tick(e.t + AFTER), min(S.tick(e.t + 2.0), len(pose))
    units = S.units(pose)
    row["size"] = float(np.linalg.norm(np.ptp(units[a:b], axis=0) * np.array([S.WEIGHT.get(k, 1.0) for k in S.AXES])))
    if not new:
        return row | dict(point=0)
    onset = min(at for at, _ in new)
    row["start"] = onset / HZ - e.t
    most = max((m for _, m in new), key=lambda m: m.size)  # what shows most says what it was. A tremble on the side does no harm
    row["fits"] = most.axis in (S.EARS, S.COCK) or not any(m.axis == most.axis and m.kind in AGAIN and m.cycles >= 2 for _, m in new)
    yaw = pose[:, S.YAW]
    before = float(np.median(yaw[max(0, S.tick(e.t - .5)) : S.tick(e.t + AFTER)]))
    slow = np.convolve(np.abs(np.gradient(yaw)) * HZ < 10, np.ones(10), "valid") == 10
    rests = [i for i in range(onset + 15, min(onset + 150, len(slow))) if slow[i]]
    goal, ends = side(e.bearing or 0.0), float(yaw[rests[0]]) if rests else float(yaw[min(onset + 150, len(yaw) - 1)])
    there = {x.id: S.actor_bearing(x, e.t + 2) for x in s.actors if x.kind == "person" and x.asset and x.path[0][0] <= e.t + 2 <= x.path[-1][0]}
    talk = {x.who for x in s.speech if x.words and x.t < e.t + 3 and x.t + x.words[-1][2] > e.t - 2}
    people = [b for who, b in there.items() if who in talk or b == min(there.values(), key=lambda p: abs(p - before))]  # whoever it was with, or who talks
    row["place"] = bool(abs(ends - goal) <= abs(before - goal) + AWAY or any(abs(ends - p) <= ON for p in people))
    row["looked"] = bool(any(abs(yaw[i] - goal) <= ON for i in rests))
    stop = S.tick(e.t + CALM_S)
    low, high = np.percentile(S.units(twin)[max(0, S.tick(e.t - 2)) : stop][:, POSTURE], USUAL, axis=0)
    posture = units[onset:stop][:, POSTURE]
    near = (np.maximum(low - posture, posture - high) / ROOM).max(1) <= 1
    away = np.flatnonzero(~near)
    row["over"] = bool(not len(away) or (np.convolve(near[away[0]:], np.ones(15), "valid") == 15).any())
    return row | dict(point=int(row["fits"] and row["place"] and row["over"]))


def points(s, pose, twin, e, later=(), name="main"):
    """(points, costs, row) in one scene. A third or later identical noise costs one if the answer is as strong as the first was."""
    row = mark(s, pose, twin, e, name)
    cost = 0
    if row["seen"]:
        for o in later[1:]:
            if o.t + 2 < s.seconds:
                cost += mark(s, pose, twin, o, name)["size"] >= 0.85 * row["size"]
    return row["point"], cost, row


def flawless(t, trace, e):
    """The measured pose if the body did what it does in ``t``, the scene without the noise, and on top of that started at the noise as v62 did in
    its release test. What this earns shows how well an answer can be told from everything else the body does."""
    command, begin = trace.command.astype(float), S.tick(e.t + 0.75)
    u = np.interp(np.arange(len(command) - begin) / HZ, [0, 0.24, 0.36, 0.76], [0, 1, 1, 0])
    for name, far in STARTLE.items():
        command[begin:, FIELDS.index(name)] += far * u * u * (3 - 2 * u)
    plant, awake = Plant(t.seed), [AWAKE.get(name, 0.0) for name in FIELDS]
    plant.reset(awake)
    plant.step(awake)
    return np.array([plant.step(np.float32(row)) for row in command])


def lead(ours, theirs, clips, draws=10000, seed=0):
    """``ours`` and ``theirs``: {family: [net points of its events]}, in the same scenes. ``clips``: {family: the clip of its first noise}.
    (lead, low, high) in points of 100. A family has one vote. Families and clips are resampled in turn, and the wider interval counts."""
    families = sorted(ours)
    if families != sorted(theirs) or any(len(ours[f]) != len(theirs[f]) for f in families):
        raise ValueError("both bodies have to answer the same noises")
    gap = np.array([np.mean(ours[f]) - np.mean(theirs[f]) for f in families])
    rng, out = np.random.default_rng(seed), []
    for groups in (families, [clips[f] for f in families]):
        names, at = np.unique(groups, return_inverse=True)
        times = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), draws)[:, at]
        out.append(np.percentile(times @ gap / np.maximum(times.sum(1), 1), [2.5, 97.5]))
    low, high = max(out, key=lambda x: x[1] - x[0])
    return 100 * gap.mean(), 100 * low, 100 * high


# What gets a table of its own and no points -------------------------------------------------------


def aside(s, siblings=()):
    """[(group, event)]: odd noises, dull ones, falls, and loud noises in music. A fall counts from when it can be seen for what it is."""
    quiet, any_time = list(busy(s)), list(busy(s, music=False))
    loud = [e for e in s.events if e.kind in LOUD]
    for e in s.events:
        group = dict(odd_sound="odd", drop_object="fall").get(e.kind) or ("dull" if e.kind == "nothing" and e.about == "sound" else "")
        if group and _has_room(s, e, quiet) and not _shown(s, e, siblings) and not any(abs(o.t - e.t) < 2 for o in loud):
            yield group, e
        elif e in loud and _has_room(s, e, any_time) and not _has_room(s, e, quiet) and not _shown(s, e, siblings):
            yield "in music", e


def never(s, group, e):
    """The scene without it. What would have fallen stays where it was."""
    s = copy.deepcopy(s)
    s.events = [x for x in s.events if x != e]
    fell = group == "fall"
    s.sounds = [x for x in s.sounds if not (-0.02 < x.t - e.t < (1.5 if fell else 0.02) and (not fell or abs(x.bearing - e.bearing) < 1))]
    for a in s.actors if fell else ():
        if a.id != e.about:
            continue
        a.actions = [x for x in a.actions if not (x[2] == "drop" and x[0] <= e.t + 0.1 <= x[1] + 0.1)]
        if a.kind == "object":
            stays = [row for row in a.path if row[0] <= e.t + 1e-3]
            a.path = [*stays, (s.seconds + 1, *stays[-1][1:])]
    return s


GLASS = "Shatter"
DULL = "water", "nature", "mechanical", "household"


def instead(s, library, what):
    """The scene with another sound for every shout, the same shout always the same one. ``glass``: breaking, from recordings for training.
    ``dull``: what ``situation.background`` takes for a noise that never matters, as quiet as there, from recordings of the dev split."""
    clips = library.find("train", kind=GLASS) if what == "glass" else [r for family in DULL for r in library.find("dev", family=family)]
    clips, s, now = sorted(clips, key=lambda r: r["id"]), copy.deepcopy(s), {}
    for x in s.sounds:
        if any(e.kind == "bang" and abs(e.t - x.t) < 0.02 for e in s.events):
            draw = zlib.crc32(f"{s.opening or s.id} {x.asset}".encode())
            clip = clips[draw % len(clips)]
            x.asset, x.label, x.end = f"fsd/{clip['id']}", clip["kind"], round(x.t + min(clip["n"] / 16000, 6), 3)
            x.gain_db = x.gain_db if what == "glass" else round(-14 + 7 * (draw // 1000 % 100) / 99, 1)
            now[round(x.t, 3)] = clip["kind"]
    s.events = [replace(e, text=now.get(round(e.t, 3), e.text)) if e.kind == "bang" else e for e in s.events]
    for a in s.actors if what == "dull" else ():  # nobody jumps at rain
        a.actions = [x for x in a.actions if x[2] != "startle"]
    return s


# What Play could not give -------------------------------------------------------------------------


def as_in_play(s):
    """The scene as a body wakes into it in Play: calm, at home, and told of later moods by one of four names."""
    named = [replace(d, modes=DEMEANOR[play_v62.mood(d.modes)]) if d.modes else d for d in s.directives]
    return replace(s, persona="at_home", modes=DEMEANOR["calm"], directives=named)


PAINTED, panorama = stage.ROOMS, stage.panorama


@lru_cache(maxsize=8)
def cleared(bakes, room, perch):
    """The backdrop with every head in it blurred, also where a far turn shows it mirrored."""
    data, picture = panorama(bakes, room, perch)
    picture, soft = picture.copy(), cv2.GaussianBlur(picture, (0, 0), 2 * stage.PER_DEG)
    for box in PAINTED[room][1]["offset" if perch.endswith("offset") else "room"]:
        for bearing, elevation, distance, _ in stage.Stage._resident(None, box):
            half = math.degrees(math.atan(HEAD_M / 2 / distance)) + 2
            rows, columns = (slice(*(max(0, round((x + way * half) * stage.PER_DEG)) for way in (-1, 1))) for x in (stage.TALL - elevation, stage.SIDE - bearing))
            picture[rows, columns] = soft[rows, columns]
    return data, picture


@contextmanager
def bare_walls():
    """Every room of the dev scenes has a face in its backdrop. With two faces in view Play follows them in another way than one, and its gaze swayed
    around somebody who sat still. Here nobody is painted on the wall, neither in the pictures nor in the simulated tracks."""
    stage.ROOMS, stage.panorama = {room: (row, dict(room=[], offset=[])) for room, (row, _) in PAINTED.items()}, cleared
    try:
        yield
    finally:
        stage.ROOMS, stage.panorama = PAINTED, panorama


# Bodies -------------------------------------------------------------------------------------------


class Still(Puppet):
    def think(self, tick, obs):
        pass


class Fidget(Puppet):
    """Something every second or so, whatever happens."""

    def reset(self, situation):
        super().reset(situation)
        self.next = 0.0

    def think(self, tick, obs):
        if obs.now >= self.next:
            self.next = obs.now + self.rng.uniform(.6, 1.4)
            if self.rng.random() < .35:
                self.look(tick, self.rng.uniform(-40, 40))
            else:
                self.play(tick, GESTURES[str(self.rng.choice(sorted(GESTURES)))])


def _alone(s, make):
    return run(s, make(), perceive=glimpse, plant=Plant(s.seed)), {}


def _heard(s, make):
    return play_heard(s, make())[2], {}


HUMAN = frozenset({"Yell", "Screaming"})  # all shouts of the dev scenes are recordings of these
FLAGGED = 0.4, 0.2  # how often the real sensor said speech in the 1.2 s after sudden loud lasting sounds, and at other times. Two sessions of 25 December
SLOW = dict(play_v62.PASSES, heads=play_v62.PASSES["look"])
BRAINS = None  # shared by the processes of ``play``


@lru_cache(maxsize=4)
def installed(slow, flag):
    return play_v62.Installed(BRAINS, passes=SLOW if slow else play_v62.PASSES, flag=flag)


def _installed(s, slow=False, voices=False, flag=None):
    """v62 as Play has it. ``voices``: the direction sensor takes a shout for speech, and v62 turns towards it. Nobody knows yet what the real one
    says of a shout, so both are played, and v70 has to be better than either. ``flag``: as unsteady as the real one was with other sounds.
    ``slow``: every pass takes as long as one that looks at the pictures."""
    body, library = installed(slow, flag), assets()[1]
    body.sound = render(s, library)
    if voices:
        rows = [(x.t, True) for x in s.speech if x.asset and x.who != "loopy"] + [(x.t, x.label in HUMAN) for x in s.sounds] + [(x.t, False) for x in s.music]
        body.sound.speech[:] = [speech for _, speech in sorted(rows, key=lambda r: r[0])]  # in the order of ``soundscape.render``
    return run(s, body, plant=Plant(s.seed), lanes={}), body.status


BODIES = {"still": partial(_alone, make=Still), "fidget": partial(_alone, make=Fidget),
          "rules": partial(_heard, make=named("body_gym.v70.watch:RulesController")), "sensed": partial(_heard, make=lambda: named("body_gym.v70.sense:controller")()),
          "v62": _installed, "v62-voices": partial(_installed, voices=True), "v62-flicker": partial(_installed, voices=True, flag=FLAGGED),
          "v62-slow": partial(_installed, slow=True)}


# Playing ------------------------------------------------------------------------------------------


def film(job):
    """One scene with one body, kept in ``path``. Seconds it took."""
    body, s, path = job
    if path.exists():
        return 0.0
    cv2.setNumThreads(1)  # the other processes want theirs
    began = time.time()
    with bare_walls():
        trace, told = BODIES[body](s)
    path.parent.mkdir(parents=True, exist_ok=True)
    half = path.with_suffix(".half.npz")
    np.savez_compressed(half, situation=np.array(json.dumps(s.json())), command=trace.command.astype(np.float32), measured=trace.measured.astype(np.float32),
                        labels=np.array(json.dumps(trace.labels, default=float)), doing=np.array(json.dumps(trace.doing, default=float)), told=np.array(json.dumps(told, default=str)))
    half.rename(path)
    return time.time() - began


def kept(path) -> tuple[Situation, Trace, dict]:
    with np.load(path) as f:
        s = situation(json.loads(str(f["situation"])))
        return s, Trace(s.id, f["command"], f["measured"], labels=json.loads(str(f["labels"])), doing=json.loads(str(f["doing"]))), json.loads(str(f["told"]))


def scenes(seeds, shouts="", asides=True):
    """What there is to answer in these families, and {name: scene} to be played: each scene as it is, and once without every noise."""
    catalog, library = assets()
    rows, out = [], {}
    for seed in seeds:
        family = [as_in_play(s) for s in generate("dev", seed, catalog)]
        if shouts:
            family = [instead(s, library, shouts) for s in family]
        for i, s in enumerate(family):
            found = [("dull" if shouts == "dull" else "counted", e, later) for e, later in counted(s, family[:i]) if not shouts or e.kind == "bang"]
            found += [(group, e, []) for group, e in aside(s, family[:i])] if asides and not shouts else []
            clip = {round(x.t, 3): x.asset for x in s.sounds}
            for k, (group, e, later) in enumerate(found):
                name = f"{seed}-{i}"
                out[name], out[f"{name}-{k}"] = s, without(s, e, later) if e.kind in LOUD else never(s, group, e)
                rows.append(dict(seed=seed, group=group, event=asdict(e), later=[asdict(o) for o in later], clip=clip.get(round(e.t, 3), ""), with_=name, without=f"{name}-{k}"))
    return rows, out


def play(out, seeds, bodies, brains, workers, shouts="", asides=True):
    rows, found = scenes(seeds, shouts, asides)
    out.mkdir(parents=True, exist_ok=True)
    (out / "events.json").write_text(json.dumps(rows, indent=0))
    jobs = [(body, s, out / body / f"{name}.npz") for body in bodies for name, s in found.items()]
    jobs.sort(key=lambda j: (not j[0].startswith("v62"), -j[1].seconds))  # what takes long first
    print(f"{len(rows)} events in {len(found)} scenes, {len(jobs)} to play", flush=True)
    global BRAINS
    if any(body.startswith("v62") for body in bodies):
        BRAINS = play_v62.Brains(brains)
    began, taken = time.time(), 0.0
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) if workers else nullcontext() as pool:
        for i, seconds in enumerate((pool.map if workers else map)(film, jobs), 1):
            taken += seconds
            if i % 50 == 0:
                print(f"{i} played after {time.time() - began:.0f} s", flush=True)
    print(f"all played in {time.time() - began:.0f} s, {taken / max(1, len(jobs)):.0f} s each")


# Marking ------------------------------------------------------------------------------------------


def marks(out, body):
    """One row for each event and ruler. ``real`` and ``twin`` are what ``mark`` says with the noise and without it, and ``most`` is what a flawless
    start would have earned."""
    rows = []
    for r in json.loads((out / "events.json").read_text()):
        e, later = Event(**r["event"]), [Event(**o) for o in r["later"]]
        (s, real, _), (t, twin, _) = kept(out / body / f"{r['with_']}.npz"), kept(out / body / f"{r['without']}.npz")
        if r["group"] == "fall":
            e = replace(e, t=max(e.t, e.evident or e.t))
        jumps = [x[0] for a in s.actors for x in a.actions if x not in next((b.actions for b in t.actors if b.id == a.id), [])]
        until = S.tick(min([Event(**r["event"]).t, *jumps]))
        apart = np.abs(real.measured[:until] - twin.measured[:until])[:, :6].max(initial=0.0)
        best = flawless(t, twin, e) if r["group"] == "counted" else twin.measured
        for name in RULERS:
            for what in ("measured", "command"):
                ours, usual = getattr(real, what), getattr(twin, what)
                (p, c, a), (q, d, b) = points(s, ours, usual, e, later, name), points(t, usual, usual, e, later, name)
                most = points(s, best, twin.measured, e, name=name)[0] - q + d
                rows.append(dict(seed=r["seed"], scene=r["without"], group=r["group"], kind=e.kind, clip=r["clip"], ruler=name, pose=what, p=int(p), c=int(c), q=int(q), d=int(d), net=int(p - c - q + d),
                                 glass=e.text == GLASS, most=int(most), real=a, twin=b, differs=differs(e, ours, usual), apart=float(apart)))
    return rows


def by_family(rows, value):
    out = defaultdict(list)
    for r in rows:
        out[r["seed"]].append(value(r))
    return dict(out)


def first_clips(rows):
    return {r["seed"]: r["clip"] for r in reversed(rows)}


def pick(rows, **want):
    return [r for r in rows if all(r[k] == v for k, v in want.items())]


def chosen(rows, kind, name):
    return [r for r in pick(rows, group="counted", ruler=name, pose="measured") if kind in ("", r["kind"])]


def net(r):
    return r["net"]


def leads(rows, base, kind="", value=net, theirs=None):
    """{ruler: lead over ``base`` with its interval}, where there is anything of that kind."""
    pairs = {name: (chosen(rows, kind, name), chosen(base, kind, name)) for name in RULERS}
    return {name: lead(by_family(a, value), by_family(b, theirs or value), first_clips(a)) for name, (a, b) in pairs.items() if a}


def share(rows, value):
    """(points of 100, low, high) for one body, a vote for each family."""
    got = by_family(rows, value)
    return lead(got, {k: [0.0] * len(v) for k, v in got.items()}, first_clips(rows))


def show(x):
    return f"{x[0]:5.0f} [{x[1]:4.0f}, {x[2]:4.0f}]"


def verdict(least, most, families):
    """What the points say. The viewers and the checks have their say too. ``least`` is the smallest lead, over any rival on any ruler, and ``most``
    the one that a flawless start would have had. Where even that would hardly pass, not passing says nothing about surprises."""
    middle, low, high = least
    return "undecided" if families < 100 else "passed" if middle >= ENOUGH and low > 0 else "failed" if high < ENOUGH and most[0] >= SURELY else "undecided"


def differs(e, real, twin):
    """Whether the noise changed anything that can be seen, within the time for an answer. This is how v62's own release test judged a startle: no
    rule for what is fitting, only the same scene without the noise. Three samples in a row, on v62's ruler."""
    a, b = S.tick(e.t), S.tick(e.t + BY)
    n = min(len(real), len(twin), b)
    seen = (np.abs(np.asarray(real[a:n], float) - twin[a:n]) >= SMALL).any(1)
    return bool((np.convolve(seen, np.ones(3), "valid") == 3).any())


def caused(r):
    """All four parts, where the noise changed something that can be seen. Not in the rule, as a body that only changes its mind at a noise, and then
    goes on moving as it always does, gets this too."""
    return float(r["p"] and r["differs"])


def moved(r):
    return float(r["real"]["seen"]) - r["twin"]["seen"]


def table(found, sensor=""):
    """What ``mark`` prints. ``found`` is {body: rows of marks}, and ``sensor`` the v62 whose direction sensor is like the real one, once that is known."""
    out, glass = [], any(r["glass"] for rows in found.values() for r in rows)
    for name in RULERS:
        for pose in ("measured", "command") if glass else ("measured",):
            some = {b: got for b, rows in found.items() if (got := pick(rows, group="counted", ruler=name, pose=pose))}
            if not some:
                continue
            n = len(next(iter(some.values())))
            out.append(f"\n{n} counted noises, ruler {name}, {pose} pose\n{'':12s}net of chance         with  without  costs   seen  fits place  over  looked  start  flawless  and caused by it  differs")
            for body, rows in some.items():
                seen = [r["real"] for r in rows if r["real"]["seen"]]
                parts = [np.mean([a[k] for a in seen]) if seen else np.nan for k in ("fits", "place", "over", "looked", "start")]
                out.append(f"{body:12s}{show(share(rows, net))}{np.mean([r['p'] for r in rows]):8.2f}{np.mean([r['q'] for r in rows]):9.2f}"
                           f"{np.mean([r['c'] for r in rows]):7.2f}{len(seen) / len(rows):7.2f}" + "".join(f"{x:6.2f}" for x in parts[:3])
                           + f"{parts[3]:8.2f}{parts[4]:7.2f}{share(rows, lambda r: r['most'])[0]:9.0f}   {show(share(rows, caused))}{np.mean([r['differs'] for r in rows]):9.2f}")
    if glass and "v62" in found:
        out.append(f"\nbreaking glass visibly changes what v62 is told to do in {np.mean([r['differs'] for r in pick(found['v62'], group='counted', ruler='main', pose='command')]):.2f}. "
                   "Its release test allows 0.43 to 0.95. Outside of that something is wired up wrongly")
    wanted = [*((sensor,) if sensor else RIVALS), "still"]
    rivals = [b for b in wanted if chosen(found.get(b, []), "", "main")]
    absent = [b for b in wanted if b not in rivals]
    for body in (b for b in NEW if rivals and chosen(found.get(b, []), "", "main")):
        out.append(f"\nlead of {body} in points of 100")
        for rival in rivals:
            for kind in ("", "bang", "alarm"):
                if got := leads(found[body], found[rival], kind):
                    out.append(f"  over {rival:12s}{kind or 'all':6s} n {len(chosen(found[body], kind, 'main')):4d}  " + "   ".join(f"{k} {show(v)}" for k, v in got.items()))
            for what, value in (("caused", caused), ("differs", lambda r: float(r["differs"]))):
                out.append(f"  {'':17s}not in the rule, {what:8s}" + "   ".join(f"{k} {show(v)}" for k, v in leads(found[body], found[rival], "", value).items()))
        least, rival, name = min((v, rival, k) for rival in rivals for k, v in leads(found[body], found[rival]).items())
        most = min(v for rival in rivals for v in leads(found[body], found[rival], "", lambda r: r["most"], net).values())
        families = len(by_family(chosen(found[body], "", "main"), bool))
        said = f"nothing decided, as {' and '.join(absent)} did not play" if absent else f"points {verdict(least, most, families)}"
        out.append(f"  the smallest counts: {show(least)} over {rival}, ruler {name}. With a flawless start at every noise it would be {most[0]:.0f}. {families} families, {said}")
    old = sensor or "v62"
    for group in ("odd", "dull", "fall", "in music"):
        some = {b: got for b, rows in found.items() if (got := pick(rows, group=group, ruler="main", pose="measured"))}
        if some:
            out.append(f"\n{group}, {len(next(iter(some.values())))} of them, no points: moved in time, less what it did without")
            for b, rows in some.items():
                line = f"{b:12s}{show(share(rows, moved))}   with {np.mean([r['real']['seen'] for r in rows]):.2f}"
                if old in some and not b.startswith("v62"):
                    more = lead(by_family(rows, moved), by_family(some[old], moved), first_clips(rows))
                    line += f"   more than {old} {show(more)}" + (" A PASS IS BLOCKED" if group == "dull" and more[1] > 0 else "")
                out.append(line)
    out.append("\nhow far a body's two runs are apart before the noise, in degrees, at most: " + ", ".join(f"{b} {max(r['apart'] for r in rows):.2f}" for b, rows in found.items() if rows))
    apart = sorted({(b, r["scene"]) for b, rows in found.items() for r in rows if r["apart"] > 1})
    out += [f"NOT THE SAME BODY TWICE, play these again before any verdict: {', '.join('/'.join(x) for x in apart)}"] if apart else []
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    step = p.add_subparsers(dest="step", required=True)
    a = step.add_parser("play")
    a.add_argument("out", type=Path)
    a.add_argument("--first", type=int, default=20000)
    a.add_argument("--last", type=int, default=20060, help="the family after the last one")
    a.add_argument("--bodies", default="v62,v62-voices,sensed,still,fidget", help="some of " + ", ".join(BODIES))
    a.add_argument("--brains", type=int, default=4, help="workers with v62 on the GPU, 17 GB each")
    a.add_argument("--workers", type=int, default=8, help="scenes side by side. 0 plays them one by one in this process")
    a.add_argument("--shouts", choices=("glass", "dull"), default="", help="what to put in place of every shout")
    a.add_argument("--counted", action="store_true", help="leave out what gets no points")
    a.add_argument("--final", action="store_true", help="allow families that are not for tuning. They are played once")
    a = step.add_parser("mark")
    a.add_argument("out", type=Path)
    a.add_argument("--sensor", choices=("v62", "v62-voices", "v62-flicker"), default="", help="the one that hears shouts as the real one does, once that is known")
    a = step.add_parser("film")
    a.add_argument("scene", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--span", type=float, nargs=2)
    a = p.parse_args()
    if a.step == "play":
        if not a.final and not 20000 <= a.first < a.last <= 21000:
            p.error("only families 20000 to 20999 are for tuning")
        play(a.out, range(a.first, a.last), a.bodies.split(","), a.brains, a.workers, a.shouts, not a.counted)
    elif a.step == "mark":
        found = {body: marks(a.out, body) for body in BODIES if (a.out / body).is_dir()}
        (a.out / "marks.json").write_text(json.dumps(found, default=float))
        print(table(found, a.sensor))
    else:
        from .demo import film as draw

        s, trace, _ = kept(a.scene)
        with bare_walls():
            print(draw(s, trace, render(s, assets()[1]), a.out, silent=True, span=a.span))


if __name__ == "__main__":
    main()
