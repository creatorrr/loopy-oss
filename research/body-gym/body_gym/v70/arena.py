"""Closed loop at 50 Hz: a controller, the production writer, an optional servo plant and real delays.

Whatever Loopy sees is seen from the measured pose. The head settles short of or beyond its command,
in pitch by about 22%, so give ``run`` a ``Plant`` whenever pictures, tracks or labels depend on it.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import astuple, dataclass, field, replace

import numpy as np

from body_gym.controller import FIELDS, Writer
from loopy.judgment.facts import HOLD_S
from loopy.judgment.log import Log
from loopy.judgment.reflexes import Reflexes
from loopy.judgment.with_whom import (
    INVITES,
    TENDER,
    Along,
    Company,
    Diary,
    Names,
    first_look,
)
from loopy.motion.assist import GAZE_YAW_MAX
from loopy.motion.expression import CLAMP
from loopy.motion.mirror import Voice

from .contract import (
    DELAYS,
    HZ,
    MOTION_EVERY,
    MUSICAL,
    Directive,
    Situation,
)
from .hearing import COL
from .perceived import perceived
from .performing import Request

LIMIT = np.array([GAZE_YAW_MAX if k == "yaw" else CLAMP[k] for k in FIELDS])  # as in Play, for a look as far aside as head and torso get together
AWAKE = dict(right=-10.0, left=10.0)


@dataclass(frozen=True)
class Lane:
    """One inference loop. The next pass starts when the last one lands, or ``every`` later."""

    median: float
    p95: float
    every: float = 0.0

    def draw(self, rng):
        return self.median * math.exp(rng.normal() * math.log(self.p95 / self.median) / 1.645)


# Gemma on the Mac with camera and HUD, and the reflex on the CPU.
LANES = dict(slow=Lane(0.276, 0.41), quick=Lane(0.02, 0.03, 0.08))


@dataclass(frozen=True)
class View:
    """What had been perceived when this pass began. It lands late, as it does on the desk."""

    seen_at: float
    scene: object


@dataclass
class Trace:
    id: str
    command: np.ndarray  # (T, 9) after the writer's limits
    measured: np.ndarray  # (T, 9) after the plant
    issued: list[dict] = field(default_factory=list)
    labels: list[dict] = field(default_factory=list)
    admissions: list[dict] = field(default_factory=list)
    rejections: list[dict] = field(default_factory=list)
    doing: list[dict] = field(default_factory=list)  # what was playing, at every motion refresh
    reads: list[tuple[float, float]] = field(default_factory=list)  # slow passes: when it looked, when it landed
    reflexes: list[dict] = field(default_factory=list)
    partners: list[tuple[float, str]] = field(default_factory=list)  # whom it kept company with, a track or "", from when on

    @property
    def poses(self):
        """Measured poses with row k at k / 50 s, as ``stage`` and ``perceived`` take them."""
        return np.concatenate([self.measured[:1], self.measured])


@dataclass
class Observation:
    tick: int
    now: float
    measured: np.ndarray
    command: np.ndarray
    directives: list[Directive]  # System 2 messages that arrived on this tick
    slow: View | None  # set on the tick a pass lands, otherwise None
    quick: View | None
    log: Log
    check: object  # the writer's own clearance check, which a motion engine plans against
    beat: object = None  # the next beat as heard so far, a motion_stream.Beat
    hear: np.ndarray | None = None  # the newest row of ``hearing.features``
    room: np.ndarray | None = None  # what the microphone heard in the time of that row
    mirror: object = None  # the engine's ``loopy.motion.mirror.Mirror``, whose coupling, led and lively a judge may read


def public(situation: Situation) -> Situation:
    """What a controller may know before anything happens. The split, seed and length would let it rebuild the script."""
    return replace(situation, id="", split="train", seed=zlib.crc32(f"own dice {situation.seed}".encode()), seconds=0.0, actors=[], sounds=[], speech=[], music=[], directives=[], events=[],
                   family="", opening="", diverge=0.0)


LATE = round(DELAYS.sound * HZ)  # ticks


def arrived(rows):
    """Rows of hearing in the order in which Loopy gets them. The room before the scene opened counts as its first instant."""
    return np.concatenate([np.repeat(rows[:1], LATE, axis=0), rows])[: len(rows)]


def expected(beats, tick):
    """The next beat as it can be told by now, from ``episodes.pulse``."""
    refresh = (tick - LATE) // MOTION_EVERY
    return beats[refresh] if 0 <= refresh < len(beats) else None


class Episode:
    """Step it yourself to batch a model across many situations, or use ``run``.

    ``beats`` holds what the ear expected at every motion refresh, from ``episodes.pulse``, and ``hear``
    its 50 Hz features, one row a tick, both as they were in the room. They reach Loopy ``DELAYS.sound``
    later. A beat says when it falls, so the next ones still land where they should.
    ``room`` holds the microphone's samples in rows just as long, and just as late.
    ``ears``, an ``episodes.Ears``, makes all three as the scene goes on, because the room has the body's own motors in it as well.
    """

    def __init__(self, situation, *, perceive=perceived, plant=None, lanes=LANES, beats=(), hear=(), room=(), ears=None):
        self.ears = ears
        self.situation, self.perceive, self.plant, self.beats, self.hear, self.room = situation, perceive, plant, beats, arrived(hear), arrived(room) if len(room) else room
        self.ticks = round(situation.seconds * HZ)  # as many as the sound has
        self.writer = Writer(AWAKE)
        self.writer.motion.expression.yaw_limit = GAZE_YAW_MAX
        start = np.array(astuple(self.writer.measured), np.float32)
        if plant is not None:
            plant.reset(start)
        self.command, self.measured = (np.tile(start, (self.ticks + 1, 1)) for _ in range(2))
        if plant is not None:
            self.measured[:] = plant.step(start)  # where the head rests, which is not where it was sent
        self.log, self.tick, self.reads, self.voice = Log(), 0, [], Voice()
        # The same delays in every run, so comparisons stay paired, and in every branch of one opening,
        # so nothing the body does can differ before the branches part.
        self.rng = np.random.default_rng(zlib.crc32((situation.opening or situation.id).encode()))
        self.lanes = {k: dict(lane=v, begins=0.0, lands=v.draw(self.rng), view=None) for k, v in lanes.items()}
        self.waiting = sorted(situation.directives, key=lambda d: d.t)

    @property
    def done(self):
        return self.tick >= self.ticks

    def _land(self, name, now):
        lane, landed = self.lanes.get(name), None
        if lane is None:
            return None
        if lane["view"] is not None and lane["lands"] <= now + 1e-9:
            landed, lane["view"] = lane["view"], None
            if name == "slow":
                self.reads.append((landed.seen_at, now))
            lane["begins"] = max(now, landed.seen_at + lane["lane"].every)
            lane["lands"] = lane["begins"] + lane["lane"].draw(self.rng)
        if lane["view"] is None and lane["begins"] <= now + 1e-9:
            # Perceive now and not on landing, so that perception only ever moves forward in time.
            scene = self.perceive(self.situation, now, self.measured[: self.tick + 1])
            if self.voice.times:
                scene = replace(scene, vocal=dict(energy=round(self.voice.energy, 2), beats=self.voice.beats))
            lane["view"] = View(now, scene)
        return landed

    def observe(self) -> Observation:
        now = self.log.now = self.tick / HZ
        arrived = []
        while self.waiting and self.waiting[0].t <= now + 1e-9:
            arrived.append(self.waiting.pop(0))
        hear = self.hear[self.tick - 1] if 0 < self.tick <= len(self.hear) else None
        room = self.room[self.tick - 1] if 0 < self.tick <= len(self.room) else None
        if self.ears is not None and self.tick:
            hear, room = (rows[max(0, self.tick - 1 - LATE)] for rows in (self.ears.hear, self.ears.room))
        if hear is not None:
            self.voice.hear(now, *heard(hear))
        return Observation(self.tick, now, self.measured[self.tick], self.command[self.tick], arrived,
                           self._land("slow", now), self._land("quick", now), self.log, self.writer.motion.reach,
                           expected(self.ears.beats if self.ears else self.beats, self.tick), hear, room)

    def apply(self, pose):
        if pose is not None:
            pose = np.asarray(pose, float)
            if pose.shape == (9,) and np.isfinite(pose).all():
                self.writer.reference = dict(zip(FIELDS, np.clip(pose, -LIMIT, LIMIT).tolist(), strict=True))
            else:
                self.log.reject("", "invalid pose")
        ideal = self.writer.step(self.tick / HZ)
        self.tick += 1
        self.command[self.tick] = astuple(self.writer.motion.pose)
        self.measured[self.tick] = ideal if self.plant is None else self.plant.step(self.command[self.tick])
        if self.ears is not None:
            self.ears.listen(self.measured[self.tick])

    def trace(self) -> Trace:
        log = self.log
        return Trace(self.situation.id, self.command[1:], self.measured[1:], log.issued, log.labels,
                     log.admissions, log.rejections, log.doing, self.reads, log.reflexes)


def heard(row):
    """Level in dB, likelihood of speech and rise in dB from a row of ``hearing.features``, as ``Mirror.hear`` takes them."""
    return 30.0 * float(row[COL["outside"]]) - 60.0, float(row[COL["speech"]]), 10.0 * float(row[COL["onset"]])


def motion_stream(seed, check):
    from loopy.motion.motion_stream import MotionStream

    from .bank import Bank

    # The plan must not depend on how busy this machine is.
    return MotionStream(Bank(), check, seed=seed, clock=lambda: 0.0)


class Performer:
    """A judge wired to the production motion engine, with stops taken before any judgment.

    ``judge.reset(situation)``, then ``judge.decide(observation)`` returns (seen_at, Reaction) pairs.
    It may keep ``tracks`` {id: (seen_at, yaw, pitch)} up to date for the engine, ``cues`` (``rules.Cue``)
    that a request may be waiting for, and a ``beat`` of its own to use instead of the one in the
    observation. While a request from System 2 runs, or a stop or a hold lasts, the judge's own reactions are
    refused, as in Play. What begins an order and when it ends is one table in DESIGN.md. The pose a request
    ends in stands for a while. Reflexes play over whatever is going on.

    The body keeps company with whoever addresses Loopy (``stream.mirror``), as much as the judge's ``mirror`` says,
    0 to 1, and fully when it has no such opinion. It tries things of its own only where it is at ease enough and
    nobody is sad. At rest it holds itself as the judge's ``carriage`` says, if it has one.
    """

    REST_S = 2.0

    def __init__(self, judge, engine=motion_stream):
        self.judge, self.engine = judge, engine

    @property
    def privileged(self):
        return getattr(self.judge, "privileged", False)

    def reset(self, situation):
        self.seed, self.stream, self.halts = situation.seed, None, []
        self.still_until, self.broken_off = -math.inf, -math.inf  # until when it was told to keep still, and the last line of its own that was broken off
        self.request, self.view, self.reflexes, self.rest_until, self.mood = None, None, Reflexes(DELAYS.sound), None, "calm"
        self.company, self.names, self.partner, self.diary, self.along, self.partners = Company(), Names(), "", Diary(), Along(), [(0.0, "")]
        self.judge.reset(situation)

    def step(self, tick, obs):
        if self.stream is None:
            self.stream = self.engine(self.seed, obs.check)
        stream, now, obs.mirror = self.stream, obs.now, self.stream.mirror
        for d in obs.directives:
            if d.kind == "state":
                continue
            self.rest_until = None
            if d.kind in ("stop", "hold"):
                self._halt(now)
                self.still_until = now + HOLD_S
            else:
                self.still_until = now
            if d.kind == "perform" and d.steps:
                if self.request is None and self.diary.playing not in MUSICAL:  # drop what it was turning to, so that the first move is the one asked for
                    stream.stop(now)
                    stream.release()
                self.request = Request(d)
        if obs.quick and obs.quick.scene and self._interrupted(obs.quick.scene):
            self._halt(now)  # for this moment only
        held = now < self.still_until
        decided = self.judge.decide(obs)
        self.view = obs.quick or self.view
        self._keep_company(obs)
        stream.carriage = None if held or self.request or self.rest_until is not None else getattr(self.judge, "carriage", None)
        if reflex := self.reflexes(now, None, obs.quick and obs.quick.scene):  # as in Play, where no raw sound gets this far
            kind, bearing, size = reflex
            kind = "wince" if self.mood in TENDER else kind
            if stream.reflex(now, kind, bearing=bearing, size=size):
                obs.log.reflex(kind, bearing, size)
        if self.request:
            self._perform(obs)
        elif self.rest_until is not None and now >= self.rest_until:
            stream.release()
            self.rest_until = None
        elif stream.stopped and not held and obs.quick and not any(r.phase == "start" for _, r in decided):
            decided = [(obs.quick.seen_at, first_look(self.partner, self.mood))]
        for seen_at, reaction in decided:
            if self.request or held:
                obs.log.reject(reaction.skill, "a request has the body" if self.request else "told to keep still")
                continue
            obs.log.issue(reaction, seen_at)
            # An answer that was being worked out when the stop arrived is no longer wanted.
            old = any(seen_at <= t for t in self.halts)
            if not old and self._react(now, reaction):
                self.company.about, self.mood = reaction.about, reaction.mood
                obs.log.admit(reaction.skill)
                if reaction.phase in ("start", "revise"):  # carrying on or ending is no new movement to tell of
                    obs.log.label(reaction.skill, reaction.bearing, reaction.note)
            else:
                obs.log.reject(reaction.skill, "decided before the stop" if old else "nothing to do")
        if tick % MOTION_EVERY == 0:
            stream.refresh(now, obs.command, self._tracks(), self._beat(obs))
            self._note(obs)
        return stream.sample(now)

    def _halt(self, now):
        """Stop at once. Nothing decided or asked for before this is played after it."""
        self.stream.release()
        self.stream.stop(now)
        self.halts.append(now)
        self.request = self.judge.later = None  # nor an answer that waits for its moment

    def _interrupted(self, scene):
        """Whether somebody has just talked Loopy down. In Play that ends its turn, and the movement that goes with it."""
        over = [v.ago for v in scene.voices if v.over_me]
        broken = max((scene.t - o["ended"] for o in scene.own if o["cut"] and any(o["ended"] < ago < o["ago"] for ago in over)), default=-math.inf)
        new, self.broken_off = broken > self.broken_off + 0.1, max(broken, self.broken_off)
        return new

    def _keep_company(self, obs):
        mirror = obs.mirror
        if obs.hear is not None:
            mirror.hear(obs.now, *heard(obs.hear))
        if scene := obs.quick and obs.quick.scene:
            names = self.names.look(scene.t, scene.sights, scene.facing[0])
            for s in scene.sights:
                for look in s.looks:
                    mirror.see(names[s.id], look, obs.now)
            self.partner = self.company.partner(scene, names, getattr(self.judge, "whom", None))
        share = getattr(self.judge, "mirror", 1.0)
        mirror.who, mirror.strength = self.company.who, 0.0 if self.request else share
        if self.partner != self.partners[-1][1]:
            self.partners.append((obs.now, self.partner))
        mirror.lead = self.company.at_ease(share, self.mood)
        if news := self.along(mirror, obs.now):
            obs.log.label(news[0], note=news[1])

    def _react(self, now, reaction):
        if self.rest_until is not None and reaction.phase == "start":
            self.stream.release()
            self.rest_until = None
        if reaction.about and reaction.mood in TENDER:  # sympathy stays with the face it is for, whatever the clip would do with the head
            return self.stream.react(now, reaction, keep=("yaw", "body"))
        return self.stream.react(now, reaction)

    def _beat(self, obs):
        return getattr(self.judge, "beat", None) or obs.beat

    def _tracks(self):
        return {**getattr(self.judge, "tracks", {}), **(self.request.spots if self.request else {})}

    def _perform(self, obs):
        scene = self.view.scene if self.view else None
        if scene is not None:
            self.request.look(scene)
        if self.request.step(obs, self.stream, scene, self._tracks(), getattr(self.judge, "cues", ()), self._beat(obs)):
            return
        if self.request.run.outcome != "finished":
            return self._halt(obs.now)
        self.request, self.rest_until = None, obs.now + self.REST_S

    def _note(self, obs):
        self.diary(obs.log, self.stream, obs.now, self.request.about if self.request else self.company.about, self.request is not None)


def run(situation, controller, **options) -> Trace:
    """``controller.reset(situation)`` then ``controller.step(tick, observation)`` -> pose or None.

    A controller marked ``privileged`` sees the whole script. Only reference policies may be.
    """
    episode = Episode(situation, **options)
    controller.reset(situation if getattr(controller, "privileged", False) else public(situation))
    while not episode.done:
        seen = episode.observe()
        episode.apply(controller.step(seen.tick, seen))
    return replace(episode.trace(), partners=getattr(controller, "partners", []))


__all__ = ["INVITES", "LANES", "Episode", "Lane", "Log", "Observation", "Performer", "Trace", "View", "public", "run"]
