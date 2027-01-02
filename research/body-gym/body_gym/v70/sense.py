"""What is happening, learned. ``rules.py`` then chooses, live and with whole reactions.

``Watcher`` needs these facts about a moment. On the robot they come from:

| Fact | Comes from | Learned here |
|---|---|---|
| people, things, pets, their signs, facing | face, hand and object detector, the measured pose | |
| direction of a sound or voice | direction sensor | |
| words of a line, its start and end, its name in it | speech recogniser | |
| Loopy's own words and whether it is speaking | its own playback | |
| requests, stops, holds, mood, setting | System 2 and the deterministic path | |
| tempo and next beat | ``beat.BeatTracker`` on ``hearing.features`` | |
| a sound began: what, how loud, how long ago | ``Ear`` | yes |
| music, tapping, a drop, music stopped | ``Ear`` | yes |
| somebody is speaking, and with how much energy | ``Ear`` | yes |
| what a line is for: praise, bad news, a joke | a reader of its words so far, such as ``Written`` | yes |

``Listener`` turns the ear's opinions into things with a start of their own, ``Meanings`` does the same
for lines, and ``Sense`` puts both in place of everything the simulated perception knew by name. So
``Watcher``, the rules, the reflexes and a waiting request all run on evidence, and none sees the script.
A change to the rules needs no training here.

    python -m body_gym.v70.sense sounds OUT --split train --families 970   # features and what was true
    python -m body_gym.v70.sense ear OUT ear.npz                           # fit and calibrate the ear
    python -m body_gym.v70.sense read OUT --reader DIR --split train       # what every line is for, as it unfolds
    python -m body_gym.v70.sense small EPISODES OUT --lines ..             # the same as input for a network

``body_gym.v70.sense:controller`` runs the trained parts in the arena, wherever a tool takes a controller, and
``body_gym.v70.sense:seeing`` the look reader beside them, which needs a GPU.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from loopy.judgment.facts import Heard, Tune, Voice
from loopy.judgment.live import ENDED_S, FADED_DB, PAUSES_S
from loopy.judgment.live import WHAT as NAMES
from loopy.judgment.looks import AGO, EVERY_S, Noticed, six, spoken
from loopy.judgment.meaning import SILENT_S, Meanings, Reading, told
from loopy.judgment.watch import DULL, Judge
from loopy.motion.dance import SURE
from loopy.sound.names import BELIEVED, LAYER, WINDOW_S, Namer, fetch, fetched

from .arena import Episode, Lane, Performer, public
from .contract import (
    CAMERA_LAG_S,
    DELAYS,
    HZ,
    MOTION_EVERY,
    TRACK_FPS,
    Situation,
)
from .hearing import COL
from .hearing import HOME as SOUND_HOME
from .mind import HEAR, SLOW, WIDTH, Runner, pack, softmax
from .soundscape import KIND, LEVEL
from .stage import pose_at

TRAINED = Path(os.environ.get("LOOPY_V70_SENSE", SOUND_HOME.parent / "night/sense"))  # ear.npz and the folder reader
LOOKS = Path(os.environ.get("LOOPY_V70_LOOKS", SOUND_HOME.parent / "reader/reader-2"))  # what ``train_context fit`` left
STEP_S = MOTION_EVERY / HZ

# The ear: what the room sounds like now -----------------------------------------------------------

WHAT = ("bang", "odd", "alarm", "laugh", "clap", "background", "music", "voice")
MUSICAL = WHAT.index("music")  # those before it are noises
PEOPLES = "laugh", "clap"
FRESH_S = 1.2  # how long a new sound counts as having just begun
SOUND, MUSIC, TAPPING, DROP, VOICE = range(5)
EAR = dict(on=5, what=len(WHAT), age=2, level=2)  # ages of the newest sound and of the music, level of the sound and of the voice
FAINT, QUIET = -46.0, -31.0  # dBFS: below the first nobody notices, below the second a dull noise is background


def what_is(label, gain):
    """(index in WHAT, level) of a catalogued sound, as the rules would file it."""
    kind, family = KIND.get(label, (label, "odd"))
    level = LEVEL.get(family, -25) + gain
    known = dict(Laughter="laugh", Applause="clap").get(kind) or dict(sudden_loud="bang", alarm="alarm").get(family)
    return WHAT.index(known or ("background" if family in DULL and level < QUIET else "odd")), level


def truth(s: Situation, voice_db) -> dict[str, np.ndarray]:
    """What the ear should say on every 12.5 Hz row. ``voice_db`` is the level of the people talking, one a row."""
    n = len(voice_db)
    now = STEP_S * np.arange(1, n + 1)
    on, what = np.zeros((n, 5), np.float32), np.full(n, -1, np.int16)
    age, level = np.full((n, 2), -1, np.float32), np.full((n, 2), np.nan, np.float32)

    def since(t, seconds):
        return (now > t + 0.02) & (now <= t + seconds)

    began = [(r.t, *what_is(r.label, r.gain_db)) for r in s.sounds]
    for m in s.music:
        if m.asset.startswith("rhythm"):
            on[(now > m.beats[0]) & (now < m.beats[-1] + 0.4), TAPPING] = 1
            continue
        starts = [m.t, *(z for _, z in m.pauses)]
        playing = (now > m.t + 0.05) & (now < m.end)
        for a, z in m.pauses:
            playing &= ~((now > a) & (now < z + 0.05))
        on[playing, MUSIC], age[playing, 1] = 1, np.minimum(now - np.max([np.where(now > z, z, -1e9) for z in starts], 0), 3)[playing]
        began += [(z, WHAT.index("music"), math.nan) for z in starts if 0 <= z < m.end]
        for d in m.drops:
            on[since(d, FRESH_S), DROP] = 1
    for a, z in (x for line in s.speech if line.who != "loopy" for x in _spans(line)):
        on[(now > a) & (now < z + 0.05), VOICE] = 1
        began.append((a, WHAT.index("voice"), math.nan))
    for t, kind, db in sorted(began):  # the newest one counts
        if not db < FAINT:
            here = since(t, FRESH_S)
            on[here, SOUND], what[here], age[here, 0], level[here, 0] = 1, kind, now[here] - t, (db + 60) / 30
    level[:, 1] = np.where(on[:, VOICE] > 0, (voice_db + 60) / 30, np.nan)
    return dict(on=on, what=what, age=age, level=level)


def _spans(line, gap=0.3):
    """When a line is audible: its words, with short pauses filled."""
    out = []
    for _, a, z in line.words:
        if out and line.t + a - out[-1][1] < gap:
            out[-1][1] = line.t + z
        else:
            out.append([line.t + a, line.t + z])
    return out


def ear_network():
    import torch
    from torch import nn

    class EarNet(nn.Module):
        """The hearing half of ``mind`` with other heads, so that ``mind.Runner`` can step it."""

        def __init__(self):
            super().__init__()
            self.hear = nn.Sequential(nn.Linear(4 * HEAR, 192), nn.SiLU(), nn.Dropout(0.1), nn.Linear(192, 128))
            self.mix = nn.Linear(128, WIDTH)
            self.memory = nn.GRU(WIDTH, WIDTH, 2, batch_first=True, dropout=0.1)
            self.out = nn.ModuleDict({k: nn.Linear(2 * WIDTH, n) for k, n in EAR.items()})

        def forward(self, hear, state=None):
            x = nn.functional.silu(self.mix(self.hear(hear)))
            h, state = self.memory(x, state)
            both = torch.cat([h, x], -1)
            return {k: head(both) for k, head in self.out.items()}, state

    return EarNet()


class Ear(Runner):
    """The same network in numpy, one 80 ms row at a time. ``on`` and ``what`` come back as probabilities."""

    def step(self, hear) -> dict:
        x = self._silu(self._lin("hear.3", self._silu(self._lin("hear.0", hear))) @ self.w["mix.weight"].T + self.w["mix.bias"])
        h = self._gru(1, self._gru(0, x))
        both = np.concatenate([h, x])
        out = {k: self._lin(f"out.{k}", both) for k in EAR}
        return dict(out, on=1 / (1 + np.exp(-out["on"])), what=softmax(out["what"]))


@dataclass
class _Noise:
    began: float
    what: np.ndarray
    sure: float  # that it is a noise. Without a name for it, one that is more likely a voice or music is not told
    level: float
    bearing: float | None
    alike: int
    named: tuple = ("", 0.0)  # what the namer calls it, and how sure it is
    asked: int = 0
    known: float | None = None  # when the namer told that people laugh or clap, or never if that was no news
    peak: float = -math.inf  # dBFS
    heard: float = 0.0  # when it was last nearly as loud


class Listener:
    """Sounds and music with a start of their own, from one row of the ear after another.

    A ``loopy.sound.names.Namer`` hears better what a noise was, and is asked twice about everything that begins. The ear
    stays better at saying that something began, and at music, alarms and voices.
    """

    SURE = 0.5
    APART_S = 0.5  # two starts closer than this are one sound
    KEEP_S = 12.0
    ASKED_S = 0.5, 1.0  # after a start. The later answer wins, unless only the first was believed
    OWN_S = 0.5  # this soon after Loopy's own voice the namer may take it for somebody's

    def __init__(self, ear: Ear, namer=None):
        self.ear, self.namer = ear, namer
        self.ear.reset()
        self.tape, self.waiting, self.own = deque(maxlen=round(WINDOW_S * HZ) // MOTION_EVERY), [], -math.inf
        self.knock, self.tapped = -math.inf, -math.inf  # when something last rose sharply, and when the ear last heard tapping
        self.noises, self.tunes = [], {}
        self.voice, self.energy, self.talked = 0.0, 0.0, deque(maxlen=20)
        self.periods, self.dropped, self.waltz = deque(maxlen=25), -math.inf, False

    def __call__(self, t, hear, beat, toward, room=None):
        """``t`` is when this row sounded in the room. ``toward(when)`` is the direction sensor's reading for something that began then.
        ``room`` is what the microphone heard in the time of ``hear``, for the namer."""
        out = self.ear.step(hear)
        on, age, level = out["on"], out["age"], 30 * out["level"] - 60
        self.voice, self.energy = float(on[VOICE]), float(level[1])
        self.talked.append((t, self.voice))
        noise, tune = float(on[SOUND] * out["what"][:MUSICAL].sum()), float(on[SOUND] * out["what"][MUSICAL])
        if noise >= self.SURE or room is not None and on[SOUND] >= self.SURE:
            self._noise(t, t - float(np.clip(age[0], 0.02, FRESH_S)), out["what"][:MUSICAL] / out["what"][:MUSICAL].sum(), noise, float(level[0]), hear, toward)
        loud = 30 * float(hear.reshape(MOTION_EVERY, HEAR)[:, COL["outside"]].max()) - 60
        for n in self.noises:
            n.peak = max(n.peak, loud)
            n.heard = t if loud > n.peak - FADED_DB else n.heard
            n.bearing = toward(n.began) if n.bearing is None and t - n.began > 0.15 else n.bearing
        self.noises = [n for n in self.noises if t - n.began < self.KEEP_S]
        self._tune("music", t, max(float(on[MUSIC]), tune), t - float(np.clip(age[1], 0.05, 1.5)), toward)
        if room is not None:
            self._name(t, hear, room)
        self._tune("tapping", t, self._tapping(t, hear, float(on[TAPPING])), t - 0.3, toward)
        if beat is not None:
            self.waltz = beat.bar is not None
            if beat.sure >= SURE:
                self.periods.append(beat.period)
        elif self.periods:
            self.periods.popleft()
        if on[DROP] >= self.SURE and t - self.dropped > 3:
            self.dropped = t - 0.1

    def _noise(self, t, began, what, sure, level, hear, toward):
        like = int(hear.reshape(MOTION_EVERY, HEAR)[:, COL["repeats"]].max())
        last = self.noises[-1] if self.noises else None
        if last is None or began > last.began + self.APART_S:
            self.noises.append(_Noise(began, what, sure, level, None, 0))
        elif t - last.began < FRESH_S:  # the same sound, better heard
            last.what, last.sure, last.level = 0.5 * last.what + 0.5 * what, max(last.sure, sure), 0.5 * (last.level + level)
        now = self.noises[-1]
        now.alike = max(now.alike, min(like, sum(now.began - n.began < 15 and bool(self._called(n)[0]) for n in self.noises[:-1])))

    def _name(self, t, hear, room):
        """An answer is there by the next view."""
        for n, named in self.waiting:
            if named[0] != n.named[0] and min(named[1], n.named[1]) >= BELIEVED:
                n.known = -math.inf  # it had another name, and may have had its answer
            n.named = max(named, n.named, key=lambda name: name[1] >= BELIEVED)
        self.waiting = []
        self.tape.append(room)
        if hear.reshape(MOTION_EVERY, HEAR)[:, COL["own"]].max() > 0.5:
            self.own = t
        for n in self.noises:
            due = sum(t - n.began >= s for s in self.ASKED_S)
            if due > n.asked:
                n.asked, got = due, self.namer(np.concatenate(self.tape), t - n.began)
                mine = got.what == "speech" and self.own > n.began - self.OWN_S
                self.waiting.append((n, ("", 0.0) if mine else (got.what, got.sure)))

    def _called(self, n):
        """(name, how sure), or ("", 0) for what is not to be told as a noise."""
        name, sure = n.named
        if sure >= BELIEVED:
            if name in ("speech", "tapping"):
                return "", 0.0
            if name in PEOPLES or n.sure >= self.SURE and name in ("bang", "animal", "odd", "background"):
                return name, sure
        if n.sure < self.SURE:
            return "", 0.0
        what = WHAT[int(n.what.argmax())]
        alone = name and name != what and what in PEOPLES  # half of the laughs that only the ear hears are shouts
        return "odd" if alone else what, n.sure * float(n.what.max())

    def _tapping(self, t, hear, p):
        """The ear knows best when a rhythm is over, and misses one in four. One that only the namer knows lasts as long as its taps."""
        self.tapped = t if p >= self.SURE else self.tapped
        self.knock = t if hear.reshape(MOTION_EVERY, HEAR)[:, COL["onset"]].max() > 0.3 else self.knock
        named = any(n.named[0] == "tapping" and n.named[1] >= BELIEVED and t - n.began < 3 for n in self.noises)
        return 0.6 if named and t - self.knock < 0.7 and t - self.tapped > self.KEEP_S else p

    def _tune(self, kind, t, p, began, toward):
        """On at even odds, off below a third, so that a quiet bar does not end a song."""
        r = self.tunes.get(kind)
        if r is None or r["quiet"] is not None and p >= self.SURE:
            if p >= self.SURE:
                if r is not None and t - r["quiet"] < 0.4:
                    r["quiet"] = None
                else:
                    self.tunes[kind] = dict(began=began, quiet=None, last=t, bearing=None)
        elif r["quiet"] is None:
            if p >= 0.35:
                r["last"] = t
            elif t - r["last"] > 0.1:
                r["quiet"] = r["last"]
        r = self.tunes.get(kind)
        if r and r["bearing"] is None and t - r["began"] > 0.25:
            r["bearing"] = toward(r["began"])

    def sounds(self, t):
        out, last = [], {}
        for n in self.noises:
            what, sure = self._called(n)
            before, last[what] = last.get(what, -math.inf), n.began
            if not what or what in PEOPLES and n.began - before < PAUSES_S:  # the same people go on
                continue
            if what in PEOPLES and n.known is None:  # the ear alone tells at once, and often wrongly
                n.known = t if n.named[1] >= BELIEVED else -math.inf
            known = round(t - n.known, 2) if what in PEOPLES and n.known > 0 and t - n.heard < ENDED_S else None
            loud = "quiet" if what == "background" else "very loud" if n.level > -10 else "loud" if n.level > -17 else "ordinary"
            out.append(Heard(round(t - n.began, 2), NAMES[what], round(sure, 2), "", n.bearing, loud, t - n.began < FRESH_S, n.alike, known))
        return out[-6:]

    def music(self, t):
        out = []
        for kind, r in self.tunes.items():
            quiet = 0.0 if r["quiet"] is None else t - r["quiet"]
            if quiet < self.KEEP_S:
                bpm = 60 / float(np.median(self.periods)) if kind == "music" and len(self.periods) > 5 else None
                out.append(Tune(kind, round(t - r["began"], 2), r["quiet"] is None, round(quiet, 2), r["bearing"], bpm and round(bpm), 0,
                                round(t - self.dropped, 2) if kind == "music" and t - self.dropped < 10 else None, kind == "music" and self.waltz))
        return out

    def spoke(self, since, t):
        """How sure it is that somebody has been speaking since ``since``."""
        return max((p for at, p in self.talked if since - 0.1 <= at <= t), default=0.0)

    def silent_for(self, t):
        """Seconds since it last thought somebody was speaking."""
        return t - next((at for at, p in reversed(self.talked) if p >= self.SURE), self.talked[0][0] if self.talked else t)


# The reader: what a line is for ---------------------------------------------------------------------


def of_speaker(names, p, own):
    """{act: chance} for one speaker, from chances over names such as "room/ask" and "loopy/agree"."""
    return {n.split("/")[1]: float(v) for n, v in zip(names, p, strict=True) if n.startswith("loopy/") == bool(own)}


class Readings:
    """Passes made beforehand by ``read``, for a scene whose sound does not depend on what Loopy does."""

    def __init__(self, path):
        with np.load(path) as f:
            d = {k: f[k] for k in ("looked", "begun", "own", "p", "names")}
        self.at = {}
        for looked, begun, own, p in zip(d["looked"], d["begun"], d["own"], d["p"], strict=True):
            self.at.setdefault(round(float(looked), 2), []).append(Reading(float(begun), bool(own), of_speaker(d["names"].tolist(), p, own)))

    def __call__(self, looked) -> list[Reading]:
        return self.at.get(round(looked, 2), [])


class Written:
    """The encoder of ``lines``, which reads the words recognised so far. It says what a line is for and never what to do."""

    def __init__(self, path, device="cpu"):
        from .lines import Reader

        self.net = Reader(path, device)
        self.net.heat = json.loads((Path(path) / "reader.json").read_text())["heat"]
        self.names = ["/".join(n) for n in self.net.names]

    def by_name(self, p, own):
        return of_speaker(self.names, p, own)

    def __call__(self, questions):
        """(n, names) chances. Without a word yet, every act is as likely as any other."""
        texts = [f"{'loopy' if q['own'] else 'room'}: {q['words'] or '...'}{'' if q['over'] or not q['words'] else ' ...'}" for q in questions]
        p = self.net.chances(texts)
        for row, q in zip(p, questions, strict=True):
            if not q["words"]:
                row[:] = [(n.split("/")[0] == "loopy") == q["own"] for n in self.names]
                row /= row.sum()
        return p


# Both together ------------------------------------------------------------------------------------


class Sense:
    """Rewrites a quick view so that everything it says about sound and meaning was learned."""

    GHOST_S = 0.25  # a voice nobody transcribed is believed after this long

    def __init__(self, ear: Ear, prompt=None, slow=None, sure=0.6, namer=None):
        """``prompt`` reads the words of a line whenever there is a new one and has its answer by the next view, as
        ``Written`` can. ``slow`` maps the moment a pass of the slow lane looked to ``Reading`` rows, as ``Readings``
        does for a big model. Either may be missing, and the newest answer counts."""
        self.listen, self.prompt, self.slow, self.meanings = Listener(ear, namer), prompt, slow, Meanings(sure)
        self.room, self.heard, self.begun, self.ghost, self.asked, self.waiting = [], [], {}, None, {}, []

    def lines(self, p):
        """Take note of every line in this view, and have the new words of each read."""
        hush = self.listen.silent_for(p.t) > SILENT_S + DELAYS.sound
        lines = [(self._start(v.id, p.t - v.ago), False, v.words, told(v.words, v.quiet, hush)) for v in p.voices]
        lines += [(self._start("loopy", p.t - o["ago"]), True, o["words"], told(o["words"], o["ended"], o["ended"] > SILENT_S)) for o in p.own]
        for begun, own, words, over in lines:
            self.meanings.hear(begun, own, over, p.t, words)
        if self.prompt is not None:
            self._read(p.t, lines)

    def _read(self, t, lines):
        """Land what was asked at the last view and ask about every line that has a new word or has ended."""
        self.meanings.land(self.waiting, t)
        fresh = [(begun, own, words, over) for begun, own, words, over in lines if words and self.asked.get((own, begun)) != (words, over)]
        self.asked.update({(own, begun): (words, over) for begun, own, words, over in fresh})
        chances = self.prompt([dict(own=own, words=words, over=over) for _, own, words, over in fresh]) if fresh else []
        self.waiting = [Reading(begun, own, self.prompt.by_name(p, own)) for (begun, own, _, _), p in zip(fresh, chances, strict=True)]

    def _start(self, who, t):
        """Ages are rounded, so a line would seem to start a little differently each time."""
        known = next((b for b in self.begun.setdefault(who, []) if abs(b - t) < 0.03), None)
        if known is None:
            self.begun[who].append(known := t)
        return known

    def __call__(self, obs):
        """The observation with a learned scene in it."""
        self.heard.append(obs.hear)
        self.room.append(obs.room)
        if obs.slow is not None:
            self.land(obs.slow.seen_at, obs.now)
        if obs.quick is None:
            return obs
        p = obs.quick.scene
        tick = round(p.t * HZ)
        if tick < MOTION_EVERY:
            return replace(obs, quick=replace(obs.quick, scene=replace(p, sounds=[], voices=[], music=[])))
        now = slice(tick - MOTION_EVERY + 1, tick + 1)
        room = None if self.listen.namer is None or obs.room is None else np.concatenate(self.room[now])
        return replace(obs, quick=replace(obs.quick, scene=self.scene(p, np.concatenate(self.heard[now]), obs.beat, room)))

    def land(self, looked, now):
        """A pass of the reader that looked at ``looked`` has just finished."""
        if self.slow is not None:
            self.meanings.land(self.slow(looked), now)

    def scene(self, p, hear, beat, room=None):
        """``p`` with learned sounds, music and voices. ``hear`` is the row of ``mind.pack`` that ends now, and ``room`` its sound."""
        toward = partial(direction, p)
        self.listen(p.t - DELAYS.sound, hear, beat, toward, room)
        voices = [v for v in p.voices if v.words or self.listen.spoke(p.t - v.ago, p.t) >= Listener.SURE]
        voices = [replace(v, ago=round(p.t - self._start(v.id, p.t - v.ago), 3), tone="") for v in voices] + self._ghost(p, voices, toward)
        return replace(p, sounds=self.listen.sounds(p.t), music=self.listen.music(p.t), voices=voices)

    def _ghost(self, p, voices, toward):
        """The ear hears speech where the recogniser has none: a shout, a radio, or a mistake."""
        alone = self.listen.voice >= Listener.SURE and not any(o["speaking"] for o in p.own) and all(v.quiet for v in voices)
        if not alone:
            self.ghost = None
            return []
        self.ghost = p.t if self.ghost is None else self.ghost
        if p.t - self.ghost < self.GHOST_S:
            return []
        begun = self._start("voice ?", self.ghost - DELAYS.sound)
        return [Voice("voice ?", "", round(p.t - begun, 3), 0.0, toward(begun), "", "", False)]


def direction(p, when):
    """The direction sensor's reading for something that began at ``when``: the source nearest in time that has one."""
    known = [(abs(p.t - x.ago - when), x.bearing) for x in (*p.sounds, *p.voices, *p.music) if x.bearing is not None and (getattr(x, "going", False) or x.ago < 2.5)]
    return min(known)[1] if known else None


class Chooser(Judge):
    """The rules on what was sensed."""

    privileged = False

    def __init__(self, sense, picks=None):
        super().__init__(picks, DELAYS.sound)
        self.make, self.sense = sense, None

    def reset(self, situation):
        self.sense = self.make()
        super().reset(situation, self.sense.meanings)

    def decide(self, obs):
        if obs.quick is not None:
            self.sense.lines(obs.quick.scene)
        return super().decide(obs)


class SenseController(Performer):
    """The hand-written rules on learned evidence, for ``arena.run``. Nothing in it reads the script."""

    def __init__(self, ear: Path, prompt=None, slow=None, *, sure=0.6, picks=None, namer=None):
        super().__init__(Chooser(lambda: Sense(Ear(ear), prompt, slow, sure, namer), picks))

    def step(self, tick, obs):
        return super().step(tick, self.judge.sense(obs))


@lru_cache(maxsize=1)
def encoder(folder):
    return Written(folder)


@lru_cache(maxsize=1)
def namer():
    return Namer(LAYER, fetched() or fetch())


def controller():
    return SenseController(TRAINED / "ear.npz", encoder(TRAINED / "reader"), namer=namer())


# What only pictures tell --------------------------------------------------------------------------


class Eyes:
    """The tuned reader of ``context``, asked about one look at a time as in Play."""

    def __init__(self, folder, device="cuda"):
        from safetensors.torch import load_file

        from .context import Reader, heads

        self.reader, self.net = Reader(device, Path(folder) / "tuned"), heads().to(device)
        self.net.load_state_dict(load_file(Path(folder) / "heads.safetensors"))

    def __call__(self, moment):
        import torch

        from .context import NAMES as KINDS
        from .context import encode
        from .train_context import apply

        with torch.inference_mode():
            scores = apply(self.net, self.reader(encode(self.reader.processor, [moment])))[0]
        return dict(zip(KINDS, scores[0].sigmoid().tolist(), strict=True))


class SeeingController(SenseController):
    """Learned sound and meaning, and a reader that looks at what the camera saw, at the pace and with the delay it has on the owner's Mac."""

    privileged = True  # for the camera and the microphone alone. Nothing else gets the script
    LANE = Lane(0.064, 0.1, EVERY_S)  # measured beside Play's other workers

    def __init__(self, ear, prompt=None, slow=None, *, eyes, **options):
        super().__init__(ear, prompt, slow, **options)
        self.eyes = eyes

    def reset(self, situation):
        from .episodes import assets
        from .train_context import Camera

        super().reset(public(situation))
        self.camera, self.rng = Camera(situation, assets()[1]), np.random.default_rng(situation.seed)
        self.poses, self.pictures, self.slot, self.asked = [], deque(maxlen=round(max(AGO) / EVERY_S) + 2), 0, None
        self.pass_, self.noticed, self.told = None, Noticed(), ("", "")
        self.looks = []  # (when the newest picture was taken, when the answer landed, chances)

    def step(self, tick, obs):
        self.poses.append(obs.measured)
        self._look(obs.now)
        if obs.quick is not None:
            scene = replace(obs.quick.scene, noticed=self.noticed(obs.now))
            obs, self.told = replace(obs, quick=replace(obs.quick, scene=scene)), spoken(scene)
        return super().step(tick, obs)

    def _look(self, now):
        """Take in an answer that has landed, keep the first picture of every quarter of a second, and ask about the newest."""
        if self.pass_ and self.pass_[1] <= now:
            self.looks.append(self.pass_)
            self.noticed.land(now, self.pass_[2])
            self.pass_ = None
        while (at := math.ceil(self.slot * EVERY_S * TRACK_FPS - 1e-6) / TRACK_FPS) + CAMERA_LAG_S <= now + 1e-6:
            poses = np.array(self.poses)
            self.pictures.append((at, self.camera.stage.picture(at, poses), pose_at(poses, at)))
            self.slot += 1
        if self.pass_ is None and self.pictures and self.pictures[-1][0] != self.asked:
            self.asked = self.pictures[-1][0]
            _, pictures, heads = zip(*six(self.pictures), strict=True)
            moment = self.camera.moment(now, pictures, heads, *self.told)
            self.pass_ = self.asked, now + self.LANE.draw(self.rng), self.eyes(moment)


@lru_cache(maxsize=1)
def _eyes(folder):
    return Eyes(folder)


def seeing():
    return SeeingController(TRAINED / "ear.npz", encoder(TRAINED / "reader"), namer=namer(), eyes=_eyes(LOOKS))


# Learning the ear ---------------------------------------------------------------------------------


def sounds(seed, split, out):
    """Features and truth for every branch of one family. No body is needed, since sound does not depend on it."""
    from .episodes import assets
    from .hearing import features
    from .situation import generate
    from .soundscape import render

    catalog, library = assets()
    for s in generate(split, seed, catalog):
        audio = render(s, library)
        talk = np.sqrt((audio.levels[audio.speech] ** 2).sum(0)) if audio.speech.any() else np.zeros(audio.levels.shape[1])
        n = len(talk) // MOTION_EVERY
        db = 20 * np.log10(np.maximum(talk[: n * MOTION_EVERY].reshape(n, -1).max(1), 1e-3))
        np.savez_compressed(out / split / f"{s.id}.npz", hear=pack(features(audio.room, audio.own)).astype(np.float16), **truth(s, db))


def ear_loss(out, b):
    import torch
    from torch.nn import functional as F

    fresh = b["what"] >= 0
    parts = dict(on=F.binary_cross_entropy_with_logits(out["on"], b["on"]) * 5,
                 what=F.cross_entropy(out["what"][fresh], b["what"][fresh], label_smoothing=0.1))
    for name, scale in (("age", 1.0), ("level", 0.5)):
        known = torch.isfinite(b[name]) & (b[name] >= (0 if name == "age" else -9))
        parts[name] = scale * F.smooth_l1_loss(out[name][known], b[name][known], beta=0.1)
    return sum(parts.values()), {k: float(v.detach()) for k, v in parts.items()}


def load_sounds(root, split):
    out = []
    for path in sorted((Path(root) / split).glob("*.npz")):
        with np.load(path) as f:
            out.append({k: f[k] for k in ("hear", *EAR)})
    return out


def _window(data, rng, size, length):
    fill, rows = dict(what=-1, age=-1, level=np.nan), []
    for i in rng.integers(0, len(data), size):
        d = data[i]
        a = int(rng.integers(0, max(1, len(d["hear"]) - length + 1)))
        rows.append({k: np.pad(v[a : a + length], [(0, max(0, length - len(v)))] + [(0, 0)] * (v.ndim - 1), constant_values=fill.get(k, 0)) for k, v in d.items()})
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def _tensors(b, device):
    import torch

    return {k: torch.from_numpy(v).to(device).long() if k == "what" else torch.from_numpy(v).to(device).float() for k, v in b.items()}


def _answers(net, data, device):
    """Every row of every scene, one scene at a time and without padding: (logits, truth)."""
    import torch

    net.eval()
    with torch.no_grad():
        got = [{k: v[0].float().cpu().numpy() for k, v in net(torch.from_numpy(d["hear"][None]).to(device).float())[0].items()} for d in data]
    return ({k: np.concatenate([g[k] for g in got]) for k in EAR}, {k: np.concatenate([d[k] for d in data]) for k in EAR})


def fit_ear(train, dev, *, steps=6000, size=64, length=150, lr=1.5e-3, device="cuda", seed=0, log=print):
    import torch

    torch.manual_seed(seed)
    rng, net = np.random.default_rng(seed), ear_network().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    best, kept, began = math.inf, None, time.time()
    for step in range(1, steps + 1):
        net.train()
        b = _tensors(_window(train, rng, size, length), device)
        b["hear"] = b["hear"] * (torch.rand(size, 1, b["hear"].shape[-1], device=device) > 0.1) + 0.1 * torch.randn_like(b["hear"])  # no single band may decide
        value, parts = ear_loss(net(b["hear"])[0], b)
        opt.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        plan.step()
        if step % max(1, steps // 12) == 0 or step == steps:
            got, want = _answers(net, dev, device)
            _, held = ear_loss({k: torch.from_numpy(v) for k, v in got.items()}, _tensors(want, "cpu"))
            log(json.dumps(dict(step=step, s=round(time.time() - began), train={k: round(v, 3) for k, v in parts.items()}, dev={k: round(v, 3) for k, v in held.items()})))
            if held["on"] < best:  # its names for sounds of a kind it never met are too bold in every step, which ``calibrate`` mends
                best, kept = held["on"], {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(kept)
    return net


def calibrate(net, data, device="cuda"):
    """Scale and shift each head so that seven in ten means seven in ten, folded into the last layer."""
    import torch
    from torch.nn import functional as F

    got, want = _answers(net, data, device)
    on, truth_on = torch.from_numpy(got["on"]), torch.from_numpy(want["on"]).float()
    fresh = torch.from_numpy(want["what"]) >= 0
    what, name = torch.from_numpy(got["what"])[fresh], torch.from_numpy(want["what"])[fresh].long()
    a, b, heat = torch.ones(5, requires_grad=True), torch.zeros(5, requires_grad=True), torch.ones(1, requires_grad=True)
    opt = torch.optim.LBFGS([a, b, heat], max_iter=200)

    def closure():
        opt.zero_grad()
        value = F.binary_cross_entropy_with_logits(on * a + b, truth_on) + F.cross_entropy(what * heat, name)
        value.backward()
        return value

    opt.step(closure)
    with torch.no_grad():
        last = net.out["on"]
        last.weight.mul_(a[:, None].to(last.weight.device))
        last.bias.mul_(a.to(last.bias.device)).add_(b.to(last.bias.device))
        net.out["what"].weight.mul_(heat.item())
        net.out["what"].bias.mul_(heat.item())
    return net


def gap(p, true, bins=10):
    """Mean distance between a stated probability and how often it was right."""
    p, true = np.ravel(p), np.ravel(true).astype(float)
    at = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[at == i].mean() - true[at == i].mean()) * (at == i).mean() for i in range(bins) if (at == i).any()))


def ear_report(net, data, device="cuda"):
    """Per head: how well it separates and whether its certainty can be believed."""
    from sklearn.metrics import average_precision_score

    got, want = _answers(net, data, device)
    on = 1 / (1 + np.exp(-got["on"]))
    out = {}
    for i, name in enumerate(("sound", "music", "tapping", "drop", "voice")):
        true, said = want["on"][:, i] > 0, on[:, i] >= 0.5
        out[name] = dict(share=round(float(true.mean()), 4), precision=round(float(true[said].mean()), 3) if said.any() else None, recall=round(float(said[true].mean()), 3) if true.any() else None,
                         ranking=round(float(average_precision_score(true, on[:, i])), 3) if true.any() else None, off_by=round(gap(on[:, i], true), 3))
    fresh = want["what"] >= 0
    p = np.exp(got["what"] - got["what"].max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    named = p.argmax(1) == want["what"]
    out["what"] = dict(right=round(float(named[fresh].mean()), 3), off_by=round(gap(p.max(1)[fresh], named[fresh]), 3),
                       each={w: round(float(named[fresh & (want["what"] == i)].mean()), 3) for i, w in enumerate(WHAT) if (fresh & (want["what"] == i)).any()})
    out["age_error_s"] = round(float(np.abs(got["age"][:, 0] - want["age"][:, 0])[fresh].mean()), 3)
    voiced = np.isfinite(want["level"][:, 1])
    out["voice_level_error_db"] = round(30 * float(np.abs(got["level"][:, 1] - want["level"][:, 1])[voiced].mean()), 1)
    return out


# Reading lines ------------------------------------------------------------------------------------

OVER_S = 0.4  # a line is still read this long after its last word is known


def looks(s: Situation) -> np.ndarray:
    """(when, landed) of every pass of the slow lane. They depend on the opening alone, so no body has to move."""
    e = Episode(s, perceive=lambda *_: None)
    for tick in range(e.ticks):
        e.tick = tick
        for lane in ("slow", "quick"):
            e._land(lane, tick / HZ)
    return np.array(e.reads, np.float32).reshape(-1, 2)


def questions(s: Situation) -> list[dict]:
    """Every line in the air at every look, with the words recognised by then and no later one."""
    from .perceived import perceived

    unseen, out = replace(s, actors=[replace(a, asset="") for a in s.actors]), []  # nobody has to be drawn to be heard
    for looked in looks(s)[:, 0].tolist():
        p = perceived(unseen, looked)
        words = {(own, round(p.t - ago, 2)): w for own, ago, w in [*((False, v.ago, v.words) for v in p.voices), *((True, o["ago"], o["words"]) for o in p.own)]}
        for line in s.speech:
            own, end = line.who == "loopy", line.t + (line.words[-1][2] if line.words else 0)
            if line.t + DELAYS.sound + 0.13 <= looked <= end + DELAYS.words + OVER_S:
                out.append(dict(looked=looked, begun=line.t, own=own, asset=line.asset, words=next((w for (o, b), w in words.items() if o == own and abs(b - line.t) < 0.02), ""),
                                seconds=looked - line.t, over=looked > end + DELAYS.sound + SILENT_S))
    return out


def small(reads, reader) -> np.ndarray:
    """(looks, SLOW): each pass as the slow input of ``mind``, for a network that is told what the rules are told."""
    out = np.zeros((len(reads), SLOW), np.float32)
    for row, looked in zip(out, np.asarray(reads)[:, 0].tolist(), strict=True):
        for r in reader(looked):
            row[SIDE * r.own : SIDE * r.own + len(r.chances)] = list(r.chances.values())
            row[SIDE * r.own + SIDE - 1] = 1
    return out


SIDE = 32  # a line in the room, and after it Loopy's own


def summary(s: Situation, reader) -> np.ndarray:
    """(ticks, SLOW + 2) as ``train_context.attach`` gives them, for a scene that has not been played yet."""
    from .train_context import attach

    reads = looks(s)
    return attach(reads, small(reads, reader), round(s.seconds * HZ) // MOTION_EVERY)


def _asked(seed, split):
    """Everything a reader is asked in one family, with the act of each line to mark it by."""
    from .episodes import assets
    from .situation import generate

    catalog = assets()[0]
    act = {r["asset"]: r["act"] for r in catalog.data["lines"]}
    return [(s.id, [dict(q, act=act[q["asset"]]) for q in questions(s)]) for s in generate(split, seed, catalog)]


def read(reader, split, seeds, out, workers=2):
    """Ask ``reader`` about every line of every branch."""
    (out / split).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for family in pool.map(partial(_asked, split=split), seeds):
            p = reader([q for _, rows in family for q in rows]) if any(rows for _, rows in family) else np.zeros((0, len(reader.names)))
            for name, rows in family:
                mine, p = p[: len(rows)], p[len(rows) :]
                np.savez_compressed(out / split / f"{name}.npz", p=mine, names=np.array(reader.names), **{k: np.array([q[k] for q in rows]) for k in ("looked", "begun", "own", "asset", "act", "seconds", "words")})


def growth(root, split, first=0, sure=0.6):
    """How understanding grows as a line unfolds, and whether its certainty can be believed. One vote for each line and band."""
    rows = {}
    for path in sorted((Path(root) / split).glob("*.npz")):
        if int(path.stem.split("-")[1]) < first:
            continue
        with np.load(path) as f:
            d = {k: f[k] for k in ("p", "names", "own", "asset", "act", "seconds", "looked", "begun")}
        names = np.array([n.split("/")[1] for n in d["names"].tolist()])
        for i, p in enumerate(d["p"]):
            last = d["looked"][i] == d["looked"][(d["begun"] == d["begun"][i]) & (d["own"] == d["own"][i])].max()
            told = names[int(p.argmax())] == d["act"][i], float(p.max())
            band = next((f"{a:g}-{b:g} s" for a, b in ((0, 0.6), (0.6, 1.2), (1.2, 2), (2, 3), (3, 5), (5, 99)) if d["seconds"][i] < b))
            for key in (band, "all", *(["whole line"] if last else [])):
                rows.setdefault(("loopy" if d["own"][i] else "room", key), {}).setdefault(d["asset"][i], []).append(told)
    out = {}
    for (who, band), lines in sorted(rows.items()):
        weight = np.concatenate([np.full(len(v), 1 / len(v)) for v in lines.values()])
        right, p = np.array([r for v in lines.values() for r, _ in v], float), np.array([c for v in lines.values() for _, c in v])
        said = p >= sure
        out.setdefault(who, {})[band] = dict(lines=len(lines), right=round(float(np.average(right, weights=weight)), 3), sure=round(float(np.average(said, weights=weight)), 3),
                                             right_when_sure=round(float(np.average(right[said], weights=weight[said])), 3) if said.any() else None, off_by=round(gap(p, right), 3))
    return out


# Command line -------------------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("sounds", "ear", "read", "small"))
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--reader", type=Path, help="folder that ``lines train`` wrote")
    p.add_argument("--lines", type=Path, help="folder of ``read``")
    p.add_argument("--split", choices=("train", "dev"), default="train")
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--families", type=int, default=970)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.step == "read":
        read(Written(a.reader, a.device), a.split, range(a.first, a.first + a.families), a.source, a.workers)
        print(json.dumps(growth(a.source, a.split, a.first), indent=1))
    elif a.step == "small":
        for path in a.source.glob("*/*.npz"):
            (a.out / path.parent.name).mkdir(parents=True, exist_ok=True)
            with np.load(path) as f:
                np.save(a.out / path.parent.name / path.stem, small(f["reads"], Readings(a.lines / path.parent.name / path.name)))
    elif a.step == "sounds":
        (a.source / a.split).mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(a.workers) as pool:
            list(pool.map(partial(sounds, split=a.split, out=a.source), range(a.first, a.first + a.families)))
    elif a.step == "ear":
        from .mind import export

        train, dev = load_sounds(a.source, "train"), load_sounds(a.source, "dev")
        net = calibrate(fit_ear(train, dev, steps=a.steps, seed=a.seed, device=a.device, log=lambda s: print(s, flush=True)), dev, a.device)
        export(net, a.out)
        print(json.dumps(ear_report(net, dev, a.device), indent=1))


if __name__ == "__main__":
    main()
