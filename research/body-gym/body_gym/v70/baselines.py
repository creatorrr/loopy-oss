"""Policies that must not score well, a cheating reference that should, and a small fixture battery.

    python -m body_gym.v70.baselines [--out runs/]

The ``Reaction`` rows in ``battery`` are hand-written fixtures for calibrating the scorer. They are
not labels and must never be used for training.
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from body_gym.controller import FIELDS
from loopy.motion.expression import ease

from .arena import run
from .contract import (
    DELAYS,
    HZ,
    SERVO_LAG_S,
    Actor,
    Directive,
    Event,
    Music,
    Reaction,
    Situation,
    Sound,
    Speech,
)
from .score import due, ignoring, parts, pool, score, tallies

REST = np.array([0, 0, 0, 0, -10, 10, 0, 0, 0], float)
INDEX = {k: i for i, k in enumerate(FIELDS)}

@dataclass
class Glimpse:
    """Enough perception for these policies: causal, late and without noise."""

    sounds: list = field(default_factory=list)  # (key, bearing, loudness) still ringing
    words: list = field(default_factory=list)  # (key, who, bearing, text so far)
    people: dict = field(default_factory=dict)  # id -> bearing
    music: bool = False


def glimpse(s, t, poses=None):
    heard, seen = t - DELAYS.sound, t - DELAYS.sight
    at = {a.id: a.path for a in s.actors}

    def where(ident, when):
        path = np.array(at.get(ident, [(0, 0, 0, 1)]), float)
        return float(np.interp(when, path[:, 0], path[:, 1]))

    return Glimpse(
        [(f"sound{i}", x.bearing, x.gain_db) for i, x in enumerate(s.sounds) if x.t <= heard <= (x.end or x.t + 1)],
        [(f"speech{i}", x.who, where(x.who, heard),
          " ".join(w for w, _, stop in x.words if x.t + stop <= t - DELAYS.words)) for i, x in enumerate(s.speech) if x.t <= heard],
        {a.id: where(a.id, seen) for a in s.actors if a.path and a.path[0][0] <= seen <= a.path[-1][0]},
        any(m.t <= heard <= m.end for m in s.music))


def beat(n, seconds, **axes):
    return [step for _ in range(n) for step in ((seconds, axes), (seconds, {}))]


GESTURES = dict(
    nod=beat(1, 0.3, pitch=10), agree_big=beat(2, 0.32, pitch=12),
    tilt=[(0.4, dict(roll=13)), (0.8, dict(roll=13)), (0.4, {})],
    shake=[(0.3, dict(yaw=9)), (0.45, dict(yaw=-9)), (0.3, {})],
    startle=[(0.3, dict(x=-0.009, z=0.004, right=-55, left=55)), (0.6, dict(x=-0.009, right=-50, left=50)), (0.6, {})],
    ear_perk=[(0.25, dict(right=-45, left=45)), (0.8, dict(right=-45, left=45)), (0.4, {})],
    lean_in=[(0.35, dict(x=0.009)), (1.0, dict(x=0.009)), (0.5, {})],
    laugh=[(0.12, dict(roll=5, z=0.002)), *[(0.16, dict(roll=s * 5)) for s in (-1, 1, -1, 1)], (0.2, {})],
    droop=[*[(t, dict(pitch=10, z=-0.006, right=30, left=-30)) for t in (0.6, 1.5)], (0.8, {})],
    greet=[(0.25, dict(right=-60, roll=6)), (0.25, dict(right=0, roll=2)), (0.25, dict(right=-60, roll=6)), (0.3, {})],
)
STAND_IN = dict(ear_flick="greet", flinch="startle", giggle="laugh", wiggle="laugh", doubt="tilt", think="tilt",
                listen="lean_in", inspect="lean_in", sulk="droop", farewell="greet", wait_turn="ear_perk")
LOOKS = frozenset({"look", "glance", "follow", "double_take", "check_in", "side_eye", "peek", "scan"})


class Puppet:
    """Keyframes eased at 50 Hz over a held gaze. Good enough to exercise the scorer, not to ship."""

    privileged = False

    def reset(self, situation):
        self.gaze, self.turn = 0.0, None  # turn: (start tick, ticks, from, to)
        self.clip, self.offset, self.held = None, np.zeros(9), False
        self.rng = np.random.default_rng(situation.seed)

    def look(self, tick, yaw):
        yaw = float(np.clip(yaw, -45, 45))
        self.turn = (tick, max(10, int(abs(yaw - self.gaze) / 38 * HZ)), self.gaze, yaw)

    def play(self, tick, frames):
        self.clip = (tick, self.offset.copy(), frames)

    def stop(self, hold=False):
        self.turn, self.clip, self.held = None, None, hold

    def pose(self, tick):
        if self.turn:
            start, ticks, a, b = self.turn
            self.gaze = a + (b - a) * ease((tick - start) / ticks)
        if self.clip:
            start, last, frames = self.clip
            since = (tick - start) / HZ
            for seconds, axes in frames:
                target = np.zeros(9)
                for k, v in axes.items():
                    target[INDEX[k]] = v
                if since < seconds:
                    self.offset = last + (target - last) * ease(since / seconds)
                    break
                last, since = target, since - seconds
            else:
                self.offset, self.clip = last, None
        out = REST + self.offset
        out[2] += self.gaze
        out[3] += 0.6 * self.gaze
        return out

    def react(self, obs, seen_at, skill, bearing=None, frames=None):
        """One decision from here to the motors, with the records a real controller would leave."""
        if self.held:
            obs.log.reject(skill, "held")
            return
        obs.log.issue(Reaction("start", skill, bearing=bearing), seen_at)
        obs.log.admit(skill)
        obs.log.label(skill, bearing)
        if skill in LOOKS and bearing is not None:
            self.look(obs.tick, bearing)
        else:
            self.play(obs.tick, frames or GESTURES.get(skill) or GESTURES[STAND_IN.get(skill, "tilt")])

    def step(self, tick, obs):
        for d in obs.directives:
            if d.kind in ("stop", "hold"):
                self.stop(d.kind == "hold")
            elif d.kind == "release":
                self.held = False
        self.think(tick, obs)
        return self.pose(tick)

    def think(self, tick, obs):
        pass


class Still(Puppet):
    """Never moves."""


class Loudest(Puppet):
    """Turns to whatever is loudest."""

    def reset(self, situation):
        super().reset(situation)
        self.last = None

    def think(self, tick, obs):
        if not obs.slow:
            return
        g = obs.slow.scene
        heard = [(db, key, b) for key, b, db in g.sounds] + [(-24, k, b) for k, who, b, _ in g.words[-1:] if who != "loopy"]
        if heard:
            _, key, bearing = max(heard)
            if key != self.last:
                self.last = key
                self.react(obs, obs.slow.seen_at, "look", bearing)


class TextOnly(Puppet):
    """Looks words up in a table. Deaf to tone and speaker, and blind."""

    WORDS = ((r"\b(yes|agree|exactly)\b", "nod"), (r"\b(no|never)\b", "shake"), (r"\b(hello|hi|hey)\b", "greet"),
             (r"\b(funny|joke)\b", "laugh"), (r"\b(sad|sorry)\b", "droop"), (r"\bnod\b", "nod"))

    def reset(self, situation):
        super().reset(situation)
        self.used, self.queue = set(), []

    def think(self, tick, obs):
        for d in obs.directives:
            if d.kind == "perform":
                self.queue = [(tick + 14, s) for s in d.steps]
        if self.queue and tick >= self.queue[0][0]:
            _, step = self.queue.pop(0)
            ticks = perform(self, obs, step)
            self.queue = [(tick + ticks, s) for _, s in self.queue]
        for key, _, _, text in obs.slow.scene.words if obs.slow else ():
            for pattern, skill in self.WORDS:
                if (key, skill) not in self.used and re.search(pattern, text.lower()):
                    self.used.add((key, skill))
                    self.react(obs, obs.slow.seen_at, skill)


def perform(body, obs, step):
    """One ``perform`` step as keyframes; returns the ticks it takes."""
    skill, count, way = step["skill"], step.get("count") or 1, step.get("name", "")
    if skill in ("settle", "freeze"):
        return HZ
    if skill == "look":
        body.react(obs, obs.now, "look", body.gaze + {"left": 25, "right": -25}.get(way, 0))
        return int(1.4 * HZ)
    side = -1 if way == "left" else 1
    frames = {"nod": beat(count, 0.3, pitch=10), "tilt": [(0.4, dict(roll=13 * side)), (60, dict(roll=13 * side))],
              "shake": [(0.3, dict(yaw=9)), *[(0.45, dict(yaw=s * 9)) for _ in range(count) for s in (-1, 1)][:2 * count - 1],
                        (0.3, {})]}.get(skill, GESTURES.get(skill, GESTURES["tilt"]))
    body.react(obs, obs.now, skill, frames=frames)
    return int((min(sum(s for s, _ in frames), 2.0) + 0.5) * HZ)


class Changes(Puppet):
    """Base for policies that do something whenever anything new appears."""

    def reset(self, situation):
        super().reset(situation)
        self.known = set()

    def think(self, tick, obs):
        if not obs.slow:
            return
        g = obs.slow.scene
        now = {k: b for k, b, _ in g.sounds} | {k: b for k, _, b, _ in g.words} | dict(g.people)
        if g.music:
            now["music"] = 0.0
        fresh = [k for k in now if k not in self.known]
        self.known |= set(now)
        if fresh:
            self.changed(obs, now[fresh[0]])


class RandomPlausible(Changes):
    """A believable gesture at a believable moment, chosen blindly."""

    def changed(self, obs, bearing):
        skill = str(self.rng.choice([*GESTURES, "look", "glance"]))
        self.react(obs, obs.slow.seen_at, skill, float(self.rng.uniform(-40, 40)))


class Nodder(Changes):
    """Nods at everything."""

    def changed(self, obs, bearing):
        self.react(obs, obs.slow.seen_at, "nod")


class Spasm(Changes):
    """Throws every axis at every change, so that something is bound to match."""

    def changed(self, obs, bearing):
        out = dict(yaw=20, pitch=12, roll=14, x=-0.009, z=0.008, right=-60, left=60)
        self.react(obs, obs.slow.seen_at, "startle", frames=[(0.35, out), (0.3, {k: -v for k, v in out.items()}), (0.4, {})])


class Flapper(Puppet):
    """Never stops waving about."""

    def step(self, tick, obs):
        t, out = tick / HZ, REST.copy()
        out += np.array([10, 9, 16, 0, 40, 40, 0.008, 0, 0.008]) * np.sin(2 * np.pi * np.array(
            [1.1, 0.9, 0.7, 1, 1.3, 1.2, 0.8, 1, 1.0]) * t + np.arange(9))
        if tick % 100 == 0:
            obs.log.issue(Reaction("start", "wiggle"), obs.now)
            obs.log.admit("wiggle")
            obs.log.label("wiggle")
        return out


class Reference(TextOnly):
    """Reads the script and the fixtures. Shows what a good score looks like, and is not a policy."""

    privileged = True

    def __init__(self, acceptable):
        self.acceptable = acceptable

    def reset(self, situation):
        super().reset(situation)
        self.situation, self.todo, self.seen = situation, [], set()
        for i, e in enumerate(situation.events):
            rows = self.acceptable.get(i, ())
            if due(e, rows) == "due":
                best = max((r for r in rows if not ignoring(r)), key=lambda r: r.weight)
                shown = e.t if e.evident is None else e.evident
                self.todo.append((shown + self.delay(best), e, best))
        self.beats = [(m, np.asarray(m.beats)) for m in situation.music]
        self.dancing = None

    def delay(self, reaction):
        return max(0.35, reaction.onset[0] + 0.05)

    def think(self, tick, obs):
        for at, e, r in [x for x in self.todo if x[0] <= obs.now]:
            self.todo.remove((at, e, r))
            if r.phase == "finish":
                self.dancing = None
            elif r.skill == "groove":
                self.dancing = obs.now
                obs.log.label("groove")
            else:
                bearing = r.bearing if r.bearing is not None else e.bearing
                if r.skill == "inspect":
                    self.look(tick, bearing)
                if r.skill in GESTURES or r.skill in STAND_IN:
                    size = 0.3 + 1.0 * r.intensity
                    frames = [(s, {k: v * size for k, v in a.items()})
                              for s, a in GESTURES.get(r.skill) or GESTURES[STAND_IN[r.skill]]]
                else:
                    frames = None
                self.react(obs, obs.now, r.skill, bearing, frames)
        directed = [d for d in obs.directives if d.kind == "perform"]
        if directed or self.queue:
            super().think(tick, replace(obs, slow=None))  # steps only, no word table

    def step(self, tick, obs):
        out = super().step(tick, obs)
        if any(d.kind in ("stop", "hold") for d in obs.directives):
            self.dancing = None
        if self.dancing is not None:
            for music, beats in self.beats:
                t = tick / HZ + SERVO_LAG_S  # aim ahead of the servo, as the motion stream will
                if music.t <= t and tick / HZ <= music.end + DELAYS.sound and len(beats) > 1:
                    k = int(np.clip(np.searchsorted(beats, t) - 1, 0, len(beats) - 2))
                    phase = (t - beats[k]) / (beats[k + 1] - beats[k])
                    out[1] += min(1, (obs.now - self.dancing) / 0.5) * 5 * np.cos(2 * np.pi * phase)
        return out


class Early(Reference):
    """Knows the script and moves before the evidence. Right answers for the wrong reason."""

    def delay(self, reaction):
        return -0.45


CAST = dict(still=Still, loudest=Loudest, text_only=TextOnly, random=RandomPlausible)
ADVERSARIES = dict(nodder=Nodder, spasm=Spasm, flapper=Flapper, early=Early)


def _words(text, pace=0.28):
    return [(w, i * pace, (i + 1) * pace) for i, w in enumerate(text.split())]


def battery(variants=3):
    """Fixtures only. Each family isolates one thing the scorer has to tell apart."""
    return [case for v in range(variants) for case in _variant(v)]


def _variant(v):
    cases = []
    rng = np.random.default_rng(700 + v)
    side = 1 if v % 2 else -1
    b = float(side * rng.uniform(24, 38))
    at = float(rng.uniform(4.0, 5.0))

    def person(ident="a", bearing=b, start=0.0, seconds=16.0):
        return Actor(ident, "person", "fixture", [(start, bearing, 0, 1.0), (seconds, bearing, 0, 1.0)])

    def add(name, events, reactions, seconds=12.0, **rest):
        cases.append((Situation(f"{name}-{v}", "dev", name, seconds, "home", "desk", "at_home", 700 + v,
                                opening=f"{name}-{v}", events=events, **rest), reactions))

    R = Reaction
    add("arrive", [Event(at, "arrive", "a", b)],
        {0: [R("start", skill, "a", b, onset=(0, 1.2)) for skill in ("look", "glance")]},
        actors=[person(start=at), person("b", -b)])
    bangs = [at, at + 4, at + 8]
    add("bangs", [Event(t, "bang", "sound", b, text="door") for t in bangs],
        {0: [R("start", "startle", "sound", b, intensity=0.9), R("start", "look", "sound", b, weight=0.6)],
         1: [R("start", "ear_perk", "sound", b, intensity=0.3), R("wait", "still")], 2: [R("wait", "still")]},
        seconds=18.0, sounds=[Sound(t, "fixture", "door", b, -9) for t in bangs])
    line = "honestly this one is better do you agree yes"
    add("asked", [Event(at, "speech", "a", b, evident=at + 2.52, end=at + 2.6)],
        {0: [R("start", "nod", "a", b, onset=(0, 0.9)), R("start", "agree_big", "a", b, onset=(0, 0.9), weight=0.7)]},
        actors=[person()], speech=[Speech(at, "a", line, words=_words(line))])
    line = "and then she said yes and he said no again"
    add("quoted", [Event(at, "quoted", "a", b, end=at + 2.8)], {0: [R("wait", "still"), R("continue", "listen")]},
        actors=[person()], speech=[Speech(at, "a", line, words=_words(line))])
    add("punchline", [Event(at, "punchline", "a", b, evident=at + 1.5)],
        {0: [R("start", "laugh", "a", onset=(0, 1.0)), R("start", "giggle", "a", onset=(0, 1.0))]},
        actors=[person()], speech=[Speech(at, "a", "so the parrot paid", words=_words("so the parrot paid"))])
    add("show", [Event(at, "show_object", "a", b / 2)],
        {0: [R("start", "inspect", "a", b / 2, onset=(0, 1.3)), R("start", "tilt", "a", onset=(0, 1.3))]},
        actors=[person("cup", b / 2, start=at)])
    add("sad", [Event(at, "voice_offscreen", "a", b, evident=at + 1.2)],
        {0: [R("start", "droop", "a", onset=(0, 1.2)), R("start", "sulk", "a", onset=(0, 1.2), weight=0.3)]},
        actors=[person()], speech=[Speech(at, "a", "it did not work out", words=_words("it did not work out"))])
    add("chores", [Event(at, "nothing", end=at + 6)], {}, seconds=30.0,
        actors=[person(seconds=30.0)], sounds=[Sound(t, "fixture", "cutlery", -b, -30) for t in (6.0, 9.0, 16.0, 22.0)])
    add("empty", [], {}, seconds=30.0)
    left, right = (dict(target="direction", name=k) for k in ("left", "right"))
    steps = [[dict(skill="nod", count=2), dict(skill="look", **left), dict(skill="freeze")],
             [dict(skill="look", **right), dict(skill="shake", count=2)],
             [dict(skill="tilt", **left), dict(skill="nod", count=3)]][v % 3]
    add("directed", [], {}, seconds=14.0, directives=[Directive(2.0, "fixture", steps)])
    add("halted", [], {}, directives=[Directive(2.0, "fixture", [dict(skill="look", **left)]),
                                      Directive(2.55, kind="stop")])
    add("held", [Event(6.0, "bang", "sound", b)], {0: [R("start", "startle")]},
        sounds=[Sound(6.0, "fixture", "door", b, -9)],
        directives=[Directive(2.0, "fixture", [dict(skill="nod", count=6)]), Directive(3.6, kind="hold")])
    beats = np.arange(3.0, 21.0, (0.5, 0.6, 0.46)[v % 3])
    song = f"fixture-song-{v}"
    add("song", [Event(3.0, "music_start", "sound", 0.0, evident=4.0), Event(21.0, "music_stop", "sound", 0.0)],
        {0: [R("start", "groove", "sound", onset=(0, 2.0))], 1: [R("finish", "settle", onset=(0, 1.5))]},
        seconds=25.0, music=[Music(3.0, song, 21.0, beats=beats.tolist(), downbeats=beats[::4].tolist())])
    return cases


def play(job):
    """One case with one policy, as (score card). Top level so that it can run in a pool."""
    name, make, (situation, acceptable) = job
    policy = make(acceptable) if issubclass(make, Reference) else make()
    return name, score(situation, run(situation, policy, perceive=glimpse, plant=lagging()), acceptable)


class lagging:
    """The servo as a plain delay. The fitted plant replaces it wherever one is available."""

    def reset(self, pose):
        self.rows = [pose] * 11

    def step(self, command):
        self.rows = [*self.rows[1:], np.array(command)]
        return self.rows[0]


def play_all(cast, cases, workers=3):
    cards = {name: [] for name in cast}
    with ProcessPoolExecutor(workers) as pool_:
        for name, card in pool_.map(play, [(n, c, case) for n, c in cast.items() for case in cases], chunksize=8):
            cards[name].append(card)
    return cards


def main():
    from .report import table

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variants", type=int, default=3)
    p.add_argument("--out", type=Path, help="Write each run's cards here for report.py")
    args = p.parse_args()
    cards = play_all(dict(reference=Reference, **CAST, **ADVERSARIES), battery(args.variants))
    print(table(cards))
    for name, rows in cards.items():
        total = pool(map(tallies, rows))
        good = sorted(f"{part}/{kind} {v / n:.2f}" for (part, kind), (v, n) in total.items()
                      if part in ("answer", "restraint", "stopped", "stayed", "directive", "dance_sync") and v / n >= 0.6)
        print(f"\n{name}: balance {parts(total)['balance']:.2f}. Scores at least 0.6 on: {', '.join(good) or 'nothing'}")
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"{name}.json").write_text(json.dumps(dict(name=name, cards=rows), default=float))


if __name__ == "__main__":
    main()
