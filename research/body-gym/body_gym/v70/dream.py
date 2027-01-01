"""Loopy dreams: made-up evenings of 20 minutes to two hours, through the whole of her on virtual time, watched for what nobody sees at the desk.

Real are the host, the only writer, the policy, the streaming body with its judgment, engine and dance, the fitted motors, and in some evenings
the ears. Made up are the people, what they do and say (written lines, with what the line reader of Play made of them), songs and noises, the
camera's eyes, the microphone array, the recogniser and the voice model. All of them are as late as on the robot, and wrong now and then.
``dream_checks`` watches every tick.

    PYTHONPATH=.:src:research/body-gym python -m body_gym.v70.dream OUT --book BOOK.json --first 0 --many 100 --workers 36

``dream_book`` makes the book. Without the recorded sounds of the gym every evening has ears that are told what there is to hear. No loudspeaker, camera, microphone, robot or service is touched. An evening depends on its number alone.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import contextlib
import heapq
import itertools
import json
import logging
import math
import os
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from loopy.contracts.performance import Seen, read_performance
from loopy.judgment.mind import QUICK_SOUND_LATE_S, LiveMind
from loopy.motion.bank import Bank
from loopy.motion.body import BodyState
from loopy.motion.body_policy import BodyPolicy
from loopy.motion.expression import FIELDS
from loopy.motion.motion import Motion
from loopy.motion.motion_stream import Beat
from loopy.motion.stream_body import StreamBody
from loopy.perception.watching import Known, Person
from loopy.runtime.host import LoopyHost
from loopy.runtime.runtime import Channel, Effect, Source, State
from loopy.sound.room import Halt, Hark, Named, Voice
from loopy.sound.words import Line

from .plant import Plant
from .situation import INSTRUCTIONS, steps_of

SEED, LAG_S, EAR_S, WORD_S = 20261228, .43, .24, .23  # how late a picture, a sound and a written word are here
HALF_VIEW, SEES_M = 34., 4.5
KINDS = dict(family=.24, party=.13, dinner=.1, music=.14, tense=.1, quiet=.09, alone=.05, orders=.08, child=.07)
STORMS = 500  # from this number on every third evening is one
SPOTS = ("blue", "orange", "red", "green", "white")
STOP_WORDS = frozenset("stop freeze wait halt ruko bas still hold".split())
ANSWERS = dict(ask=("plain", "question", "story", "correct"), tease=("delight", "quote", "disagree", "sulky"), joke=("delight",), praise=("delight",), scold=("sad", "sulky"), sorry=("agree",),
               hello=("greet",), goodbye=("farewell",), bad_news=("sad",), good_news=("delight",), chat=("agree", "question"), command=("agree", "disagree"), stop=("agree",), play=("delight",),
               call=("greet", "question"), excited=("delight",), whisper=("doubt",), correction=("correct",))
NAMED = ("nod", "shake", "wiggle", "look_up", "look_down", "look_left", "look_right", "tilt_left", "tilt_right")
GAMES = ([dict(when="music_start", skill="groove", until="music_stop")], [dict(when="music_start", skill="groove", until="music_stop"), dict(when="music_stop", skill="freeze", until="music_start")],
         [dict(when="laugh", skill="giggle")], [dict(when="clap", skill="take_bow")], [dict(when="arrive", skill="perk_up")], [dict(when="bang", skill="startle")])
REAL = time.monotonic, asyncio.to_thread


class Loop(asyncio.SelectorEventLoop):
    """Time passes only while everybody sleeps."""

    now = 1000.

    def time(self):
        return self.now

    def _run_once(self):
        if not self._ready:
            self.now = max(self.now, min((h._when for h in self._scheduled if not h._cancelled), default=0.))
        super()._run_once()


@dataclass
class Said:
    """A line in the room. ``ends`` says when each word has been said."""

    who: object
    text: str
    act: str
    ours: bool
    began: float
    words: list
    ends: list
    key: int = 0
    cut: float = math.inf  # nobody writes down what comes after this, because Loopy speaks

    @property
    def over(self):
        return self.ends[-1] + .1


class Someone:
    """One person: where they are, what they look at and how they hold their head."""

    def __init__(self, rng, name, child=False):
        self.rng, self.name, self.child, self.here = rng, name, child, False
        self.way = [(0., 100., 3., 8.)]  # when, bearing, metres, elevation. In between they walk
        self.busy, self.eyes, self.before, self.looks_since = False, "away", "away", 0.
        self.moves, self.dances, self.track, self.seen_at, self.shake = [], 0., None, -math.inf, rng.uniform(0, 6, 4)
        self.usual = tuple(rng.normal(0, 2.5, 3))
        self.known, self.voice, self.talks_until, self.calls = rng.random() < .6, f"S{int(rng.integers(1, 99))}", -math.inf, False

    def place(self, t):
        a = self.way[0]
        for b in self.way[1:]:
            if t < b[0]:
                u = min(1., max(0., (t - a[0]) / max(1e-6, b[0] - a[0])))
                u = u * u * (3 - 2 * u)
                return tuple(p + u * (q - p) for p, q in zip(a[1:], b[1:], strict=True))
            a = b
        return a[1:]

    def go(self, t, bearing, metres, elevation, seconds):
        self.way = [(t, *self.place(t)), (t + seconds, bearing, metres, elevation)]

    def look(self, t, at):
        if at != self.eyes:
            self.before, self.eyes, self.looks_since = self.eyes, at, t

    def head(self, t):
        """Roll, pitch and yaw as seen from Loopy, without what is usual for them."""
        a, b, c, d = self.shake
        roll, pitch, yaw = 2 * math.sin(.7 * t + a) + 1.2 * math.sin(1.9 * t + b), 2 * math.sin(.5 * t + c), 2.5 * math.sin(.4 * t + d)
        aside, u = dict(loopy=0., other=38. * (1 if d > 3 else -1), away=30. * (1 if c > 3 else -1), down=8.), min(1., max(0., (t - self.looks_since) / .5))
        u = u * u * (3 - 2 * u)  # a head takes half a second to turn
        yaw += (1 - u) * aside[self.before] + u * aside[self.eyes]
        pitch += 16. * ((1 - u) * (self.before == "down") + u * (self.eyes == "down"))
        for kind, begin, count, size in self.moves:
            u = (t - begin) / .5
            if 0 <= u < count:
                s = size * math.sin(2 * math.pi * u)
                roll, pitch, yaw = (roll + s, pitch, yaw) if kind == "tilt" else (roll, pitch + s, yaw) if kind == "nod" else (roll, pitch, yaw + 1.4 * s) if kind == "shake" else (roll, pitch, yaw)
        if self.dances:
            pitch += 7 * math.sin(2 * math.pi * t / self.dances)
            roll += 6 * math.sin(math.pi * t / self.dances)
        return roll, pitch, yaw


class Eyes:
    """What the camera shows of them, as ``perception.watching.Watching`` tells it. Who is out of its view for five seconds comes back as somebody new."""

    def __init__(self, world):
        self.world, self.fault, self.picture, self.told, self.serial, self.number = world, None, (0, 0., 0., ()), [], 0, 0
        self.curios = SimpleNamespace(spots=(), light=None, window=None, status=lambda: {})
        self.ghost, self.crowd, self.lag = None, SimpleNamespace(roll_gain=1.1), LAG_S
        self.closer, self.small = False, ()  # and the faces on a telephone that is held up

    def look(self):
        w, rng = self.world, self.world.eye_rng
        at = w.now - self.lag
        roll, pitch, yaw = w.posed(at)
        shown = []
        for s in w.people:
            if not s.here:
                continue
            bearing, metres, elevation = s.place(at)
            dx, dy = bearing - yaw, elevation + pitch
            if abs(dx) > HALF_VIEW + 2 or abs(dy) > 24 or rng.random() < .03 or metres > SEES_M:
                continue
            if s.track is None or at - s.seen_at > 5.:
                self.serial += 1
                s.track, s.born = f"p{self.serial}", at
            s.seen_at = at
            shown.append(self._person(s.track, at, s.born, bearing, metres, elevation, dx, dy, None if rng.random() < .1 else s.head(at), s, rng))
        if self.ghost and self.ghost[1] < at < self.ghost[2]:
            shown.append(self._person("g" + str(self.ghost[3]), at, self.ghost[1], self.ghost[0], 2., 0., self.ghost[0] - yaw, pitch, (0., 0., 0.), None, rng))
        elif rng.random() < 1 / 15 / 400:  # the eyes take a cushion for a face now and then
            self.serial += 1
            self.ghost = float(rng.uniform(-50, 50)), at, at + float(rng.uniform(.2, 1.3)), self.serial
        self.number += 1
        self.picture = self.number, at, yaw, tuple(shown)

    @staticmethod
    def _person(track, at, born, bearing, metres, elevation, dx, dy, head, s, rng):
        x, y, half = .5 - math.tan(math.radians(dx)) / 1.485, .5 - math.tan(math.radians(dy)) / .829, .06 / max(.3, metres)
        box = x - half, y - 1.9 * half, x + half, y + 1.9 * half
        whole, about = box[0] > 0 and box[2] < 1 and box[1] > 0 and box[3] < 1.05, {}
        if head is not None:
            jitter = rng.normal(0, .5 + .3 * metres, 3)
            about = dict(roll=float(head[0] + jitter[0]), pitch=float(head[1] + jitter[1]), yaw=float(head[2] + jitter[2]), usual=(0., 0., 0.) if s is None else s.usual, known=dict(angles=Known(.9, at)))
        facing = head is not None and abs(head[2]) < 25 and head[1] < 12
        talks = s is not None and s.talks_until > at
        contact = None if head is None else max(0., at - s.looks_since) if s is not None and s.eyes == "loopy" and facing else 0.
        return Person(track, at, born, .9, bearing + float(rng.normal(0, .25)), elevation, metres, metres * math.sin(math.radians(bearing)), box, whole, facing,
                      mouth=None if head is None else 1.6 if talks else .3, energy=.8 if s is not None and s.dances else .3 if talks else .1, contact=contact, **about)

    def on_screen(self, now=None):
        return self.small if self.closer else ()

    def events(self, since):
        return tuple(e for e in self.told if e.noticed > since)

    def forget(self, now):
        self.told, self.picture = [], (0, 0., 0., ())


class ToldEars:
    """Ears that are told what is to be heard, as late as the quick way for sound, and that get some of it wrong."""

    reports, fault, taps, speaker_s = ("bang", "clap", "music_start", "music_stop", "drop", "silence"), None, (), .31

    def __init__(self, world):
        self.world, self.sung = world, None
        self.forget(0.)

    def forget(self, now):
        self.found, self.named, self.fresh, self.halts, self.room = [], [], [], [], collections.deque(maxlen=50)

    def tick(self, now):
        w, at = self.world, now - EAR_S
        song, talks = w.song_at(at), w.voice_at(at)
        level, music = -58., 0.
        if song:
            level, music = song.level, .985 if song.plain else .6
        if (hum := w.hum_at(at)) is not None:
            level, music = max(level, hum), max(music, .75 + .2 * math.sin(at / 3))
        level = max(level, -26. if talks else -99., *(n[2] for n in w.noises if n[1] <= at < n[1] + n[3]), -99.)
        self.room.append(Hark(at, level + 3 * math.sin(at * 9), .93 if talks and not song else .3 if talks else .05, 0., -99., music))

    def beat(self, now):
        w, at = self.world, now - EAR_S
        song = w.song_at(at)
        if song is None or at < song.found:
            hums = w.hum_at(at) is not None and math.sin(at / 11) > .97  # a machine has a beat now and then, and never a sure one
            return Beat(math.ceil(now / .52) * .52, .52, sure=.35) if hums else None
        sure = min(.95, .2 + .15 * (at - song.found)) if song.plain else .45
        drop = max((d for d in song.drops if d <= at), default=-math.inf)
        return Beat(song.next(now), song.period, (.5,) * 8, .8 if any(0 < d - at < 5 for d in song.drops) else 0., drop, sure)

    def _drain(self, name):
        out = getattr(self, name)
        setattr(self, name, [])
        return out

    def heard(self, now):
        return self._drain("found")

    def names(self, now):
        return self._drain("named")

    def begun(self):
        return self._drain("fresh")

    def stops(self):
        return self._drain("halts")

    def tune(self):
        sung, self.sung = self.sung, None
        return sung

    def harks(self):
        out = list(self.room)
        self.room.clear()
        return out

    def speaking(self, now):
        w = self.world
        return Voice(now - EAR_S, .6, 4., 0.) if w.voice_at(now - EAR_S) and not (w.own_at(now - EAR_S) and w.now % 1 < .7) else None

    def hear(self, *_):
        pass

    played = hush = moved = hear


class Words:
    """The quick recogniser. It hears nobody while Loopy speaks, and a word wrong now and then."""

    def __init__(self, world):
        self.world, self.fault = world, None
        self.forget(0.)

    def lines(self):
        now, out = self.world.now, []
        for s in self.world.lately:
            if s.began < self.since or s.tv and s.key % 3:
                continue
            n = sum(1 for e in s.ends if e + WORD_S <= now and e < s.cut)
            if n:
                out.append(Line(s.key, s.began, " ".join(s.heard[:n]), n == len(s.words) and now > s.over + .6, s.ends[n - 1]))
        return out[-8:]

    def forget(self, now):
        self.since = now

    def hear(self, *_):
        pass

    hush = played = hear

    def status(self):
        return {}


class Reader:
    """What the line reader of Play (m400) made of each line while it unfolded, read beforehand. It takes a moment."""

    def __init__(self, world):
        self.world, self.era, self.waiting, self.unread = world, 0, [], 0

    def ask(self, key, *, own, words, over):
        text = f"{'loopy' if own else 'room'}: {words}{'' if over else ' ...'}"
        row = self.world.book.read.get(text) or self.world.book.read.get(text.removesuffix(" ..."))
        self.unread += row is None
        self.waiting.append((self.world.now + .06, key, dict(row) if row else {"plain" if own else "chat": .7}))
        return True

    def answers(self):
        now = self.world.now
        ready, self.waiting = [(k, c) for t, k, c in self.waiting if t <= now], [w for w in self.waiting if w[0] > now]
        return ready

    def forget(self):
        self.waiting, self.era = [], self.era + 1

    def status(self):
        return {}


class Book:
    def __init__(self, path):
        raw = json.loads(Path(path).read_text())
        self.read, self.rows = raw["read"], collections.defaultdict(list)
        for r in raw["rows"]:
            self.rows["orders" if r.get("order") else "voiced" if "id" in r else "written", r["who"], r["act"]].append(r)


@dataclass
class Song:
    begin: float
    end: float
    period: float
    found: float  # when its beat is known
    level: float
    bearing: float
    plain: bool = True  # whether it is music to the ears. Some songs pass for noise
    gaps: list = field(default_factory=list)
    drops: tuple = ()
    beats: np.ndarray | None = None

    def next(self, now):
        if self.beats is not None:
            i = int(np.searchsorted(self.beats, now))
            return float(self.beats[min(i, len(self.beats) - 1)])
        return self.begin + math.ceil((now - self.begin) / self.period) * self.period


class World:
    """Everything that is true this evening, and who does what in it."""

    def __init__(self, number, book, seconds=None, kind=None, **traits):
        self.number, self.book = number, book
        self.rng = rng = np.random.default_rng((SEED, number))
        self.eye_rng, self.ear_rng, self.voice_rng = (np.random.default_rng((SEED, number, k)) for k in range(1, 4))
        self.kind = kind or str(rng.choice(list(KINDS), p=np.array([*KINDS.values()]) / sum(KINDS.values())))
        if kind is None and number >= STORMS and number % 3 == 0:
            self.kind = "storm"  # everything at once
        long = rng.random() < (.8 if self.kind == "quiet" else .2)  # two hours without a word
        self.seconds = seconds or float(rng.uniform(4200, 7200) if long else np.exp(rng.uniform(math.log(1200), math.log(4200))))
        chances = dict(slow=.2, link=.2, hat=.15, real_ears=.2, noises=.6, halfway=.25, please=.5, quick=.7, stalls=.35, view=.3, cut=.15, voices=.5, names=.5, looks=.6)
        self.traits = {k: bool(rng.random() < p) for k, p in chances.items()}
        if self.kind == "storm":
            self.seconds = seconds or min(self.seconds, float(rng.uniform(1200, 2700)))
            self.traits |= dict.fromkeys(("slow", "link", "hat", "noises", "quick", "stalls", "cut", "voices", "names", "looks"), True)
        self.traits |= traits
        self.people, self.lately, self.noises, self.hums, self.own = [], collections.deque(maxlen=12), collections.deque(maxlen=12), [], collections.deque(maxlen=12)
        self.song, self.song_over, self.gestured = None, -math.inf, -math.inf
        self.keys = itertools.count(1)
        self.trail = collections.deque(maxlen=150)  # (when, roll, pitch, yaw) as measured
        self.due = []  # what is still to be heard, by when it can be told
        self.notes = []  # (when, what) of the script, for whoever reads a find
        self.happens = "", -math.inf  # what only pictures tell, and until when
        self.p = None

    @property
    def now(self):
        return time.monotonic()

    def note(self, what):
        self.notes.append((round(self.now - self.zero, 1), what))

    # What is true at a moment.

    def posed(self, at):
        row = self.trail[-1] if self.trail else (0., 0., -9., 0.)
        for row in reversed(self.trail):
            if row[0] <= at:
                break
        return row[1:]

    def song_at(self, t):
        s = self.song
        return s if s is not None and s.begin <= t < s.end and not any(a <= t < b for a, b in s.gaps) else None

    def voice_at(self, t):
        return next((s for s in reversed(self.lately) if s.began <= t < s.over), None)

    def own_at(self, t):
        return any(a <= t < b for a, b in self.own)

    def hum_at(self, t):
        return next((level for a, b, level, _ in self.hums if a <= t < b), None)

    def here(self):
        return [s for s in self.people if s.here]

    # What happens.

    def later(self, seconds, call):
        heapq.heappush(self.due, (self.now + seconds, next(self.keys), call))

    def noise(self, kind, bearing=None, level=-18., seconds=.3):
        """A sound that is no word: bang, clap, laugh, alarm, animal, odd or background."""
        now, rng, ears = self.now, self.ear_rng, self.p.ears
        bearing = float(rng.uniform(-110, 110)) if bearing is None else bearing
        self.noises.append((kind, now, level, seconds, bearing))
        if ears.__class__ is ToldEars:
            self.later(EAR_S, lambda: ears.fresh.append(now))
            if kind in ("bang", "clap") and rng.random() < .8 or kind == "alarm" and rng.random() < .3:
                self.later(EAR_S, lambda: ears.found.append(Seen("clap" if kind == "clap" else "bang", now)))
        else:
            self.p.sounds.noise(kind, bearing, level, now)
        what = kind if rng.random() < .85 else str(rng.choice(["bang", "clap", "laugh", "odd", "background", "speech"]))
        for late in (.71, 1.2):
            self.later(late, lambda: self.p.told_names.append(Named(now, what, float(rng.uniform(.45, .97)), "odd")))

    async def play_song(self, seconds, *, gaps=None, period=None):
        rng, now = self.rng, self.now
        song = None
        self.song_gaps = [(a - now, b - now) for a, b in gaps or ()]
        if self.p.sounds is not None:
            song = self.p.sounds.song(seconds)
        period = song.period if song else period or float(60 / rng.uniform(62, 178))
        begin = now + .05
        self.song = Song(begin, begin + seconds, period, begin + float(rng.uniform(1.2, 6)), float(rng.uniform(-34, -20)), float(rng.uniform(-60, 60)), rng.random() < .85,
                         gaps if gaps is not None else [(begin + a, begin + a + float(rng.uniform(.3, 1.6))) for a in rng.uniform(8, max(9, seconds), int(rng.random() < .5))],
                         tuple(begin + d for d in sorted(rng.uniform(10, max(11, seconds), int(rng.integers(0, 3))))), song.beats if song else None)
        self.note(f"a song at {60 / period:.0f} beats a minute for {seconds:.0f} s" + "" * self.song.plain + " that passes for noise" * (not self.song.plain))
        self.song.level = song.level if song else self.song.level
        ears = self.p.ears
        if ears.__class__ is ToldEars and self.song.plain:
            self.later(float(rng.uniform(.6, 2)), lambda: ears.found.append(Seen("music_start", begin)))
        for s in self.here():
            s.dances = period if rng.random() < .3 else 0.
        await asyncio.sleep(seconds + .05)
        end = self.song_over = self.now
        if ears.__class__ is ToldEars:
            self.later(float(rng.uniform(.3, 1.)), lambda: ears.found.append(Seen("music_stop", end)))
            if rng.random() < .5:
                from loopy.sound.tune import Note, Tune

                self.later(.9, lambda: setattr(ears, "sung", (end - period / 2, Tune(tuple(Note(k, 1., 60. + k) for k in range(8)) + (Note(8, 2., 60.),), period, 0, False, 1.))))
        for s in self.people:
            s.dances = 0.
        self.note("the song is over")

    def pick(self, who, acts, kind=None):
        real = self.p.sounds is not None
        for shelf in ("voiced",) if real else (kind,) if kind else ("written", "voiced"):
            rows = self.book.rows[shelf, who, str(self.rng.choice(acts))]
            if rows:
                return rows[int(self.rng.integers(len(rows)))]
        return None

    async def say(self, who, acts, ours, *, kind=None, tv=False, wait=True):
        """Somebody says a line of one of these acts."""
        row = self.pick("room", acts, kind)
        if row is None or not (who.here or tv or who.calls):
            return None
        rng, now = self.rng, self.now
        if "id" in row:
            shift = row["words"][0][1]
            words, ends = [w for w, _, _ in row["words"]], [now + .05 + b - shift for _, _, b in row["words"]]
        else:
            words = row["text"].split()
            ends = (now + .05 + np.cumsum(rng.uniform(.16, .42, len(words)) + .18 * np.array([w[-1] in ",.!?…" for w in words]))).tolist()
        said = Said(who, " ".join(words), row["act"], ours, now, words, ends, next(self.keys))
        said.tv, said.ordered = tv, bool(row.get("order")) and ours
        said.voice = who.voice if rng.random() < .95 else "S1"
        said.heard = [w if rng.random() > .02 else "the" for w in words]
        self.lately.append(said)
        who.talks_until = said.over
        self.p.checks.said(said)
        if self.p.sounds is not None:
            self.p.sounds.voice(row, who.place(now), now)
        for w, e in zip(words, ends, strict=True):
            hit = w.strip(".,!?…").casefold() in STOP_WORDS
            if self.p.ears.__class__ is ToldEars and (hit and self.ear_rng.random() < .85 or self.ear_rng.random() < .0006):
                sure = bool(hit and self.ear_rng.random() < .75)
                self.later(max(0., e - now) + .25, lambda e=e, sure=sure: self.p.ears.halts.append(Halt(e, "stop", sure)))
        lag = float(rng.uniform(.7, 1.6))
        for i in {*range(2, len(words), 3), len(words) - 1}:  # the conversation writes it down too, later
            self.later(max(0., ends[i] - now) + lag, lambda i=i: self.p.written(said, i + 1))
        self.later(max(0., ends[-1] - now) + .05, lambda: self.p.voice.hears(said))
        if wait:
            await asyncio.sleep(said.over - now)
        return said


class VoiceModel:
    """System 2: it answers after a second or two, asks things of the body, changes its mind, and is cut off."""

    def __init__(self, world):
        self.world, self.rng, self.jobs, self.count = world, world.voice_rng, set(), 0

    def go(self, job):
        task = asyncio.ensure_future(job)
        self.jobs.add(task)

        def over(task):
            self.jobs.discard(task)
            if not task.cancelled() and (wrong := task.exception()) is not None:
                self.world.p.checks.broke("a request has failed", wrong)
        task.add_done_callback(over)

    def hears(self, said):
        w = self.world
        if said.tv and self.rng.random() < .97 or w.host.runtime.snapshot.state != State.ENGAGED:
            return
        if w.own_at(w.now) and said.ours and self.rng.random() < .6:
            self.cut()
        if (said.ours or self.rng.random() < .08) and self.rng.random() < .93:
            self.go(self.answer(said))

    def cut(self):
        """Somebody talks her down."""
        p, now = self.world.p, self.world.now
        p.host.runtime.interrupt()
        p.policy.interrupt_playback()
        p.motion.expression.clear_playback()
        self.world.own = collections.deque(((a, min(b, now)) for a, b in self.world.own if a < now), maxlen=12)
        self.world.p.checks.asked = None
        self.world.note("she is talked down")

    async def answer(self, said):
        rng, w = self.rng, self.world
        await asyncio.sleep(float(rng.uniform(.6, 2.4)))
        if w.host.runtime.snapshot.state != State.ENGAGED or w.voice_at(w.now):
            return
        chance = dict(command=.75, stop=.6, play=.8, call=.35).get(said.act, .13)
        if rng.random() < chance:
            self.order("stop" if said.act == "stop" and rng.random() < .7 else "dance" if said.act == "play" and rng.random() < .6 else None)
        if rng.random() < .85:
            row = w.pick("loopy", ANSWERS.get(said.act, ("plain",)))
            if row and "id" not in row and rng.random() < .08:  # she tells a story
                row = dict(text=" ".join([row["text"], *(more["text"] for _ in range(int(rng.integers(2, 7))) if (more := w.pick("loopy", ("story", "plain", "quote", "punchline"))))]))
            self.speak(row)

    async def soon(self, row):
        await asyncio.sleep(float(self.rng.uniform(.5, 7)))
        self.speak(row)

    def speak(self, row):
        w, rng = self.world, self.rng
        if row is None or w.p.motion.body.state != BodyState.AWAKE:
            return
        self.count += 1
        words, turn, marked = row["text"].split(), f"turn{self.count}", w.p.policy.marked_playback
        start, gap = w.now + .1, (row["words"][-1][2] - row["words"][0][1]) / len(words) if "id" in row else float(rng.uniform(.24, .36))
        for i in range(len(words)):
            marked.words(turn, " ".join(words[:i + 1]))
            marked.receive(turn, int(gap * 48000))
            marked.schedule(turn, start + i * gap, int(gap * 24000))
        w.p.motion.expression.env.note_voiced(start, gap * len(words))
        w.own.append((start, start + gap * len(words)))
        w.host.observe_provider("assistant_text", utterance=turn, at=w.now, text=row["text"], provisional=False, holding=False, status="complete")
        if w.p.sounds is not None:
            w.p.sounds.own(row, start)
        for s in w.lately:
            if s.over > start:
                s.cut = min(s.cut, start)

    async def asks(self):
        """What the connection to GPT-Live wants to know of the judgment twenty times a second, and the dashboard every few seconds."""
        w, p, heard, told = self.world, self.world.p, 0., None
        for tick in itertools.count():
            await asyncio.sleep(.05)
            now, mind = w.now, p.policy.judging
            if mind is not None:
                if mind.floor(now, heard, tick % 3 == 0, tick % 4) is not None:
                    heard = now if tick % 40 == 0 else heard
                mind.breaks_in(now), mind.question(now), mind.ours(now - 4, now), mind.shown(now), mind.meant(), mind.speaker(now), mind.unseen(now)
                if tick % 20 == 0:
                    told = mind.company_for_system_2(), mind.doings(now), mind.lately(now), mind.remark(now), told and None
            if tick % 100 == 0:
                json.dumps((w.host.status(), p.policy.shared_context(now)), default=str)

    async def track(self):
        """Robotics ER follows a thing that somebody carries about, for as long as that takes."""
        w, rng, outputs = self.world, self.rng, self.world.host.outputs
        effect, at, way = self._effect("track_at", Source.EMBODIED, 30.), float(rng.uniform(-40, 40)), float(rng.uniform(-14, 14))
        if not str(outputs.track_at(effect, at, -8., ttl=float(rng.uniform(4, 8)))).startswith("Queued"):
            return
        for _ in range(int(rng.integers(10, 200))):
            await asyncio.sleep(.1)
            at = float(np.clip(at + .1 * way, -60, 60))
            way = float(rng.uniform(-14, 14)) if rng.random() < .05 else way
            if rng.random() < .9:
                outputs.update_track(effect, at, -8. + 4 * math.sin(w.now), w.now - .1)
        w.p.motion.end_track(effect)

    def _effect(self, kind="direct_body", source=Source.PRIMARY, lease=20.):
        self.count += 1
        host = self.world.host
        return Effect(f"ask{self.count}", host.runtime.snapshot.scope, source, Channel.MOTION, kind, host.clock() + lease)

    def ask(self, lease=20., **args):
        return self.world.host.outputs.body_tool(self._effect(lease=lease), dict(dict(instruction="Go."), **args))

    def order(self, kind=None, follow=True):
        """One request of the body. Half of them are followed at once by another."""
        w, rng, p = self.world, self.rng, self.world.p
        kinds = dict(perform=.3, named=.2, stop=.07, hold=.05, release=.08, follow=.08, dance=.08, game=.05, look=.05, state=.04, routine=.02, around=.03, exact=.05, track=.04, sound=.05)
        kind = kind or str(rng.choice(list(kinds), p=np.array([*kinds.values()]) / sum(kinds.values())))
        said = dict(status="")
        try:
            if kind in ("perform", "dance"):
                text = INSTRUCTIONS[int(rng.integers(len(INSTRUCTIONS)))][1] if kind == "perform" else str(rng.choice(["groove for=20", "headbang for=12", "groove until=music_stop | take_bow", "sway for=15", "antenna_dance for=10"]))
                for name, there in (("{a}", "left"), ("{b}", "right"), ("{o}", "cup"), ("{w}", "you")):
                    text = text.replace(name, there)
                plan = dict(steps=steps_of(text), style=str(rng.choice(["calm", "curious", "delighted", "playful", "sad", "tender"])))
                read_performance(plan)
                said = self.ask(lease=float(rng.choice([20., 60.])), perform=plan)
            elif kind == "named":
                said = self.ask(movement=str(rng.choice(NAMED)), speed=str(rng.choice(["slow", "normal", "fast"])), size=str(rng.choice(["small", "normal", "maximum"])), cycles=int(rng.integers(1, 5)),
                                **(dict(endpoint=str(rng.choice(["hold", "return"]))) if rng.random() < .4 else {}))
            elif kind == "exact":
                said = self.ask(movement=str(rng.choice(["look_left", "look_right", "look_up", "look_down"])), degrees=float(rng.integers(3, 40)))
            elif kind == "stop":
                said = self.ask(instruction="Hold your head still.", hold_across_interruptions=True)
            elif kind == "hold":
                said = self.ask(perform=dict(steps=[dict(skill=str(rng.choice(["freeze", "hold"])), for_s=float(rng.uniform(1, 15)))]))
            elif kind == "release":
                said = self.ask(instruction="Resume.", purpose="release", **(dict(focus="speaker") if rng.random() < .4 else {}))
            elif kind == "follow":
                whom = str(rng.choice(["speaker", "other", "left", "right", "nearest", "talking", "each", "by_itself", "named"]))
                said = p.policy.follow(whom, str(rng.choice([s.name for s in w.people] or ["Ada"])) if whom == "named" else "", for_s=None if rng.random() < .5 else float(rng.uniform(5, 60)))
            elif kind == "track":
                self.go(self.track())
            elif kind == "sound":  # with a laugh of hers that may never come
                sound, words = [("laugh", "Ha ha ha! Good one."), ("ta-da", "Ta-da!"), ("sneeze", "Ah-choo!"), ("voice", "Well, look at this.")][int(rng.integers(4))]
                said = self.ask(with_sound=sound, **(dict(movement="nod") if rng.random() < .3 else dict(perform=dict(steps=[dict(skill=str(rng.choice(["laugh", "sneeze", "take_bow", "bounce"])))]))))
                if rng.random() < .7:
                    self.go(self.soon(dict(text=words)))
            elif kind == "game":
                said = self.ask(perform=dict(rules=GAMES[int(rng.integers(len(GAMES)))]), lease=60.)
            elif kind == "look":
                said = dict(status=w.host.outputs.look_at(self._effect("look_at", Source.EMBODIED, 4.), float(rng.uniform(-60, 60)), float(rng.uniform(-14, 6)), ttl=float(rng.uniform(1, 3.5))))
            elif kind == "state":
                said = w.host.outputs.body_tool(self._effect("set_body_state"), dict(affect=str(rng.choice(["calm", "curious", "joyful", "concerned"]))))
            elif kind == "routine":
                said = self.ask(performance=str(rng.choice(["torso_twist", "groovy_sway_and_roll", "chicken_peck"])))
            elif kind == "around" and p.policy.lookout is not None:
                said = self.ask(look_around=dict(pace=str(rng.choice(["slow", "normal", "quick"]))), lease=60.)
        except ValueError as why:
            said = dict(status=f"refused: {why}")
        w.note(f"order {kind}: {str(said.get('status'))[:60]}")
        p.checks.ordered(kind, said)
        if follow and rng.random() < .5:
            async def then():
                await asyncio.sleep(float(rng.uniform(.03, 3)))
                if w.host.runtime.snapshot.state == State.ENGAGED:
                    self.order(follow=rng.random() < .3)
            self.go(then())


class Diarizer:
    """Tells voices apart half a second late, and with the gallery of voices whose a turn is, a second after it began. Now and then it is wrong."""

    mode = "on"

    def __init__(self, world):
        self.world = world
        self.voice = SimpleNamespace(gallery=SimpleNamespace(profiles=dict.fromkeys(s.name for s in world.people if s.known)), says=self.says)

    def _turns(self, now):
        return [(s, s.began, min(s.over, now - .5)) for s in self.world.lately if s.began < now - .5]

    def recent(self, now=None):
        now = self.world.now if now is None else now
        return self.between(now - 2.5, now, now)

    def between(self, begin, end, now=None):
        spans = [SimpleNamespace(speaker=s.voice, start=a, end=b) for s, a, b in self._turns(self.world.now if now is None else now) if b > begin and a < end]
        return SimpleNamespace(spans=spans, identities=(), generation=1) if spans else None

    def says(self, now):
        return [(s.voice, a, b, s.who.name if s.who.known and now > min(s.over + .9, a + 1.3) else "") for s, a, b in self._turns(now)]

    def offer(self, *_):
        pass

    def status(self):
        return {}


class Faces:
    """The gallery of faces: who somebody is, a second after they came into view."""

    def __init__(self, world):
        self.world = world

    def _here(self):
        by = {s.track: s for s in self.world.people if s.known and s.track}
        return [(by[p.id].name, p.head, p.born + 1.) for p in self.world.p.eyes.picture[3] if p.id in by and p.seen_at > p.born + 1.]

    def met(self):
        return self._here()

    def called(self, track):
        return next((s.name for s in self.world.people if s.track == track and s.known), "")

    def status(self):
        return {}

    def person_box(self, name):
        return next((head for called, head, _ in self._here() if called.casefold() == name.casefold()), None)


class Looks:
    """What the look reader makes of the pictures: somebody pets her, shows her something, points. About once a minute it is wrong."""

    def __init__(self, world):
        self.world, self.next = world, 0.

    def answers(self):
        now, rng = self.world.now, self.world.ear_rng
        if now < self.next:
            return []
        self.next = now + .7
        kind, until = self.world.happens
        chances = {kind: .9} if now - .6 < until else {str(rng.choice(["pet", "point", "reach", "show_object", "look_away", "approach", "conduct"])): .8} if rng.random() < .012 else {}
        return [(now - .6, chances)]

    def know(self, *_):
        pass

    forget = know

    def status(self):
        return {}


class Body(Motion):
    """The only writer. What it sends goes to the fitted motors and nowhere else."""

    def _send(self, mini, p):
        self.sent = p
        mini.take(p)


class Robot:
    """The pretended robot: it takes what it is sent."""

    pause_motion = False

    def __init__(self):
        self.sent = None

    def take(self, p):
        self.sent = p


class Provider:
    """A voice model's connection that only stays open. Its answers are ``VoiceModel``'s."""

    silent, queued_audio_seconds, interaction_status, rollover_requested, recoverable_fault = False, 0, "IDLE", False, None

    def __init__(self, host):
        self.host, self.context, self.over = host, collections.deque(maxlen=50), asyncio.Event()

    async def open(self):
        await asyncio.sleep(.4)

    async def run(self):
        await self.over.wait()

    async def close(self):
        await asyncio.sleep(.1)

    capabilities = property(lambda self: self.host.capabilities)

    def interrupt(self):
        return self.host.runtime.interrupt()

    def try_offer_audio(self, observation):
        return True

    def request_greeting(self, pending_audio=()):
        pass

    def enqueue_context(self, text, **about):
        self.context.append((text, about))
        return True


class Audio:
    """A loudspeaker that nobody hears."""

    effect_permitted = capture_listener = None
    has_pending_speech = speaker_voiced = False

    def request_interrupt(self):
        pass

    def revoke_invalid_effects(self):
        pass

    async def finish_flush(self):
        pass

    def sound_ahead(self):
        return 0.

    def stats(self):
        return {}


class House:
    """One session: what ``runtime.app`` puts together, around a world."""

    def __init__(self, world, clips, checks):
        self.world, self.clips, self.told_names, self.sounds = world, clips, [], None
        self.checks = checks(self, world)
        self.slow_until, self.pace, self.abed = -math.inf, 0., False
        self.commands = itertools.count(1)

    def clock(self):
        """What planning takes. A slow machine takes long at times."""
        self.pace += .03 if self.world.now < self.slow_until and self.world.ear_rng.random() < .12 else .0005
        return self.pace

    async def __aenter__(self):
        w, t = self.world, self.world.traits
        self.motion = Body(track=True, reach_model="refined", halfway=t["halfway"])
        self.motion.now = w.now
        from loopy.motion.moves import bundled_dances

        self.motion.libraries["pollen_dance"] = bundled_dances()
        self.host = w.host = LoopyHost(Audio(), self.motion, Provider, clock=time.monotonic, attention=SimpleNamespace(available=True, fault=None, frames=0, detections=0))
        self.policy = self.host.body_policy = self.motion.body_policy = BodyPolicy(
            self.host, SimpleNamespace(uses_conversation=True, uses_words=True, uses_direction=True, started=False), self.measured)
        self.motion.movements.read_pose = self.measured
        self.eyes, self.voice = Eyes(w), VoiceModel(w)
        self.ears = ToldEars(w)
        if t["real_ears"]:
            from .dream_sound import Sounds, ears, missing

            if missing() or not any(rows for (shelf, *_), rows in w.book.rows.items() if shelf == "voiced"):
                t["real_ears"] = False  # there is nothing that they could hear. The told ones do without recordings
            else:
                self.sounds, self.ears = Sounds(w), ears(self)
        self.words, self.mind = Words(w) if t["quick"] else None, LiveMind(Reader(w), Looks(w) if t["looks"] else None, seed=w.number, room=self.eyes)
        self.body = self.policy.stream = StreamBody(self.policy, self.motion, self.clips, ears=self.ears, eyes=self.eyes, words=self.words, mind=self.mind, seed=w.number, clock=self.clock,
                                                    wants_a_please=t["please"])
        self.mind.hears_after(QUICK_SOUND_LATE_S)
        if t["voices"]:
            self.host.hub.diarization = Diarizer(w)
        if t["names"]:
            self.host.faces = Faces(w)
            self.host.perception = SimpleNamespace(person_box=self.host.faces.person_box, status=dict)
        fail = self.body._fail
        self.body._fail = lambda now, wrong: (setattr(self.checks, "wrong", wrong), fail(now, wrong))[1]
        self.robot, self.jobs = Robot(), {}
        self.pose, self.plant = None, None
        link = None
        if t["link"]:
            from tests.test_lost_link import Link

            self.link = link = Link()
            link.connect, link.install = object, lambda client: None  # after half a minute the app opens another connection
            self.robot = SimpleNamespace(pause_motion=False, take=self._through_the_link)
        if t["hat"]:
            from loopy.runtime.hats import wear

            wear(self.host, self.motion, self.body)
            self.host.hats.keep, self.packets = lambda: None, itertools.count(1)
        if t["view"]:
            from .dream_view import View

            self.view = View(self)
        from loopy.providers.talk_notes import TalkNotes

        self.host.talk = TalkNotes()
        await self.host.start()
        if t["noises"]:
            self._give_noises()
        jobs = dict(watch=self.host.outputs.watch(), writer=link.write(self.host, self.robot) if link else self.motion.run(self.robot), policy=self.policy.run(), room=self.room(), camera=self.camera(), array=self.array(), asks=self.voice.asks())
        self.jobs = {name: asyncio.create_task(job, name=name) for name, job in (jobs | (link.jobs(self.host) if link else {}) | (dict(view=self.view.run()) if t["view"] else {})).items()}
        return self

    def _through_the_link(self, p):
        if time.monotonic() - self.link.heard_at > 1.:
            raise ConnectionError("lost heartbeat")
        self.link.wire = np.array([getattr(p, f) for f in FIELDS])

    def _give_noises(self):
        from loopy.sound import SoundPlayer
        from loopy.sound.cheers import Cheers

        player, audio = SoundPlayer(), self.host.audio
        player.attach(audio)
        self.host.sound_player = self.body.player = player
        self.body.cheers = Cheers(tuple(player.cheers.by_name), seed=self.world.number, clock=lambda: datetime(2026, 12, 26, 19))
        player.cheers.preload()

    async def __aexit__(self, *_):
        await self.host.close()
        for task in [*self.jobs.values(), *self.voice.jobs]:
            task.cancel()
        await asyncio.gather(*self.jobs.values(), *self.voice.jobs, return_exceptions=True)

    def measured(self):
        """Where the head really is."""
        return self.motion.pose if self.pose is None else self.pose

    # Everything that runs all the time.

    async def room(self):
        """Every 20 ms: the motors follow, sound arrives, and whatever is due is told."""
        w, ears, Pose = self.world, self.ears, type(self.motion.pose)
        original = ears.names
        ears.names = lambda now: [*(original(now) if self.sounds is None else ()), *self._names()]
        for sequence in itertools.count(1):
            now, sent = w.now, self.motion.pose
            row = [getattr(sent, f) for f in FIELDS]
            if self.plant is None:
                self.plant = Plant(w.number, row)
            at = self.plant.step(row) if not w.traits["link"] or not self.link.down else self.plant.step(self.last_row)
            self.last_row = row
            self.pose = Pose(*map(float, at))
            w.trail.append((now, *map(float, at[:3])))
            while w.due and w.due[0][0] <= now:
                heapq.heappop(w.due)[2]()
            pcm = b""
            if self.sounds is not None:
                pcm = self.sounds.tick(now, at)
            else:
                ears.tick(now)
            self.policy.offer_audio(SimpleNamespace(pcm=pcm, sequence=sequence, captured_at=now))
            self.checks.tick(now)
            await asyncio.sleep(max(.001, .02 - (w.now - now)))

    def _names(self):
        out, self.told_names = self.told_names, []
        return out

    async def camera(self):
        """Fifteen pictures a second, but for the seconds in which the camera stands still."""
        w, rng = self.world, self.world.eye_rng
        ready_at = math.inf
        while True:
            ready_at = min(ready_at, w.now) if self.policy.ready() else math.inf
            if w.now - ready_at >= LAG_S:
                self.eyes.look()
            stall = w.traits["stalls"] and rng.random() < 1 / 15 / 40
            await asyncio.sleep(float(rng.uniform(.8, 2.2)) if stall else 1 / 15)

    async def array(self):
        """The microphones' answers ten times a second: late, coarse, often "ahead" for what is aside, and now and then for no reason."""
        w, rng, last = self.world, self.world.ear_rng, (0., False)
        while True:
            await asyncio.sleep(.1)
            at = w.now - .19
            source = None
            if (s := w.voice_at(at)) is not None and rng.random() < .75:
                source = s.who.place(at)[0], True
            elif (n := next((n for n in reversed(w.noises) if n[1] <= at < n[1] + max(.25, n[3])), None)) is not None and rng.random() < .5:
                source = n[4], rng.random() < .2
            elif (song := w.song_at(at)) is not None and rng.random() < .5:
                source = song.bearing, rng.random() < .3
            if source is not None:
                off = (source[0] - w.posed(at)[2] + 180) % 360 - 180
                off = math.copysign(180 - abs(off), off) if abs(off) > 90 else off  # behind sounds like before
                if abs(off) > 15 and rng.random() < .4:
                    off = 0.
                last = float(off + rng.normal(0, 4)), source[1]
            elif rng.random() < .02:
                last = float(rng.choice([-25., 27., 58.])), rng.random() < .3
            self.policy.offer_direction(last[0], bool(last[1] and source is not None))

    def written(self, said, n):
        """The conversation has written down so many words of a line."""
        whole = n == len(said.words)
        self.host.observe_provider("user_text", utterance=f"r{said.key}", at=self.world.now, text=" ".join(said.words[:n]), user_id=said.key, user_utterance=f"u{said.key}", provisional=not whole,
                                   status="complete", tool_routed=False, **(dict(said=(said.began, said.over)) if whole else {}))

    # What people do with her.

    def command(self, name):
        return self.host.command(dict(id=f"{name}{next(self.commands)}", command=name, expected_epoch=self.host.runtime.snapshot.scope.epoch))

    async def until(self, ready, limit):
        end = self.world.now + limit
        while not ready() and self.world.now < end:
            await asyncio.sleep(.05)
        return ready()

    async def wake(self):
        self.command("wake")
        if not await self.until(lambda: self.motion.body.state == BodyState.AWAKE and self.policy.active(), 60.):
            self.checks.find("does not wake", state=str(self.motion.body.state), engaged=str(self.host.runtime.snapshot.state))
            return False
        return True

    async def bed(self, seconds):
        self.world.note("told to sleep")
        self.abed = True
        self.command("sleep")
        body = self.motion.body  # which is "held" once a link has been lost, also in bed
        up = lambda: (body.state == BodyState.ASLEEP or body.state == BodyState.HELD and body.before == BodyState.ASLEEP) and self.host.runtime.snapshot.resources_closed  # noqa: E731
        if self.world.traits["hat"] and self.host.hats.hat.on:
            await asyncio.sleep(float(self.world.rng.uniform(2, 90)))
            self.host.hats.hat.report(self.world.now, False, next(self.packets), 90)
        if not await self.until(up, 40.):
            self.checks.find("does not go to bed", state=str(self.motion.body.state), engaged=str(self.host.runtime.snapshot.state))
        await asyncio.sleep(seconds)
        self.abed = False
        await self.wake()
        self.world.note("awake again")


async def _evening(world, clips, checks):
    from .dream_script import script

    world.zero = world.now
    house = world.p = House(world, clips, checks)
    async with house:
        if await house.wake():
            house.checks.begin()
            jobs = [asyncio.create_task(job) for job in script(world, house)]
            end = world.now + world.seconds
            while world.now < end:
                await asyncio.sleep(1.)
                for task in [*jobs, *house.jobs.values()]:
                    if task.done() and not task.cancelled() and task.exception() is not None:
                        house.checks.broke("a task has ended", task.exception(), task=task.get_name())
                        end = -math.inf
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
        house.checks.finish()
    return house.checks


def dream(number, book, clips, checks=None, **about):
    """Play one evening. Returns what ``checks`` made of it (``dream_checks.Checks``)."""
    from .dream_checks import Checks

    loop = Loop()

    async def inline(call, *args, **kwargs):
        done = call(*args, **kwargs)
        return await done if asyncio.iscoroutine(done) else done

    time.monotonic, asyncio.to_thread = loop.time, inline
    asyncio.set_event_loop(loop)
    try:
        world = World(number, book, **about)
        return loop.run_until_complete(_evening(world, clips, checks or Checks))
    finally:
        time.monotonic, asyncio.to_thread = REAL
        asyncio.set_event_loop(None)
        with contextlib.suppress(Exception):
            loop.close()


_BOOK = {}


def one(job):
    number, out, path, about = job
    import cv2

    from tests.test_stream_body import STARTER

    os.nice(max(0, 10 - os.nice(0)))
    cv2.setNumThreads(1)

    if path not in _BOOK:
        _BOOK[path] = Book(path), Bank(STARTER)
        logging.getLogger().setLevel(logging.CRITICAL)
    began = time.perf_counter()
    try:
        row = dream(number, *_BOOK[path], **about).report()
    except Exception as wrong:
        row = dict(number=number, seconds=0., finds=[dict(kind="the dream broke off", t=0., what=repr(wrong)[:300], trace=traceback.format_exc()[-2500:])])
    row["took"] = round(time.perf_counter() - began, 1)
    (Path(out) / f"{number:05}.json").write_text(json.dumps(row, default=str))
    return number, row["seconds"], row["took"], collections.Counter(f["kind"] for f in row["finds"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--book", type=Path, required=True, help="the written lines and what the line reader made of them")
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--many", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seconds", type=float, help="so long each, instead of 20 minutes to two hours")
    p.add_argument("--kind", choices=[*KINDS, "storm"])
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from .dream_sound import missing

    if gone := missing():
        print(f"No evening has real ears, which are told what there is to hear instead. Not on this computer: {', '.join(gone)}", flush=True)
    about = {k: v for k, v in dict(seconds=a.seconds, kind=a.kind).items() if v is not None}
    todo = [(n, a.out, a.book, about) for n in range(a.first, a.first + a.many) if not (a.out / f"{n:05}.json").exists()]
    total, hours = collections.Counter(), 0.
    with get_context("spawn").Pool(a.workers, maxtasksperchild=4) as pool:  # an executor does not replace all of those that have done their four
        for i, (number, seconds, took, finds) in enumerate(pool.imap_unordered(one, todo)):
            hours += seconds / 3600
            total += finds
            print(f"{i + 1}/{len(todo)} evening {number}: {seconds / 60:.0f} min in {took / 60:.1f}, {dict(finds)}", flush=True)
    print(f"{hours:.1f} hours: " + ", ".join(f"{k} {v} ({v / max(hours, .01):.2f} an hour)" for k, v in total.most_common()))


if __name__ == "__main__":
    main()
