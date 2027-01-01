"""The sound of an evening for Play's own ears: free recordings, songs that the gym composes or had made, made-up voices and her own motors."""

from __future__ import annotations

import asyncio
import collections
import re
from types import SimpleNamespace

import numpy as np
from scipy.signal import oaconvolve

from loopy.sound.room import WEIGHTS, RoomEars
from loopy.sound.room_worker import QUICK_LATE_S, QUICK_LOOP_S, SPEAKER_S

from .contract import HZ, RATE
from .dream import STOP_WORDS
from .hall import _long
from .hearing import HOME, TICK
from .soundscape import VOICES, Library, _echo, loudspeaker
from .whirr import Whirr

FAMILY = dict(bang="sudden_loud", alarm="alarm", animal="animal", odd="odd", background="household")
KIND = dict(laugh="Laughter", clap="Applause")
HUMS = ("Microwave_oven", "Boiling", "Tap", "Engine", "Frying_(food)", "Rain")
_LIBRARY = []


def missing():
    """What an evening with real ears needs and this computer has not got. The gym fetches or makes it, and none of it is in the repository."""
    return [str(p) for p in (HOME / "catalog.json", HOME / "clips.i16", HOME / "songs.json", VOICES) if not p.exists()]


def library():
    if not _LIBRARY:
        _LIBRARY.append(Library())
    return _LIBRARY[0]


def loud(x, dbfs):
    x = np.asarray(x, np.float32)
    return x * np.float32(32768 * 10 ** (dbfs / 20) / (np.sqrt(np.mean(np.square(x))) + 1e-9))


class Sounds:
    """Everything that sounds just now, 20 ms at a time."""

    def __init__(self, world):
        self.world, self.library, self.rng = world, library(), np.random.default_rng((world.number, 11))
        self.at, self.playing, self.own_ears = 0, [], None
        self.whirr, self.hiss = Whirr(world.number), 32768 * 10 ** (float(self.rng.uniform(-66, -58)) / 20)
        self.on_its_way = collections.deque()

    def put(self, pcm, later=0.):
        self.playing.append((self.at + round(later * RATE), np.asarray(pcm, np.float32)))

    def tick(self, now, pose):
        x = self.rng.standard_normal(TICK) * self.hiss + self.whirr(pose)
        for begin, pcm in self.playing:
            i = self.at - begin
            if i >= 0:
                part = pcm[i:i + TICK]
                x[:len(part)] += part
            elif i > -TICK:
                part = pcm[:TICK + i]
                x[-i:-i + len(part)] += part
        self.at += TICK
        self.playing = [p for p in self.playing if p[0] + len(p[1]) > self.at]
        self.on_its_way.append(np.clip(x, -32768, 32767).astype("<i2").tobytes())
        return self.on_its_way.popleft() if len(self.on_its_way) > round(QUICK_LATE_S * HZ) else b""

    def _clip(self, *, family=None, kind=None):
        rows = [r for split in ("train", "dev") for r in self.library.find(split, family=family, kind=kind)]
        return self.library.load("fsd/" + rows[int(self.rng.integers(len(rows)))]["id"])

    def noise(self, kind, bearing, level, now):
        x = self._clip(kind=KIND[kind]) if kind in KIND else self._clip(family=FAMILY.get(kind, "odd"))
        x = x[:round((.12 if kind == "clap" else 4.) * RATE)]
        self.put(loud(x, level))

    def hum(self, seconds, side):
        """A machine, from pieces of one recording that are never as long as the last. The same two seconds over and over would be a beat."""
        kind = str(self.rng.choice(HUMS))
        clip, out, at = np.asarray(max((self._clip(kind=kind) for _ in range(4)), key=len), np.float32), np.zeros(round(seconds * RATE), np.float32), 0
        while at < len(out):
            long = max(1600, round(float(self.rng.uniform(.5, 1.)) * len(clip)))
            piece = np.resize(clip, long + int(self.rng.integers(len(clip))))[-long:].copy()
            soft = min(long // 4, RATE // 4)
            piece[:soft] *= np.linspace(0, 1, soft)
            piece[-soft:] *= np.linspace(1, 0, soft)
            out[at:at + long] += piece[:len(out) - at]
            at += long - soft
        level = float(self.rng.uniform(-46, -32))
        self.world.note(f"{kind} from {len(clip) / RATE:.0f} s of it at {level:.0f} dB")
        self.put(loud(out, level))

    def song(self, seconds):
        """One that the gym composed, or that was made for this project. Every second one comes out of a small loudspeaker."""
        from . import music

        made = [k for k, v in sorted(self.library.songs.items()) if re.fullmatch(r"s\d{3}", k) and v["split"] in ("train", "dev")]
        names = [*music.names("dev", 40), *(f"song/{k}" for k in made)]
        song = self.library.song(names[int(self.rng.integers(len(names)))], 60.)
        pcm, beats = _long(song, seconds)
        pcm = loudspeaker(pcm, self.rng) if self.rng.random() < .5 else pcm
        begin = self.world.now + .05
        gaps = self.world.song_gaps
        level = float(self.rng.uniform(-34, -20))
        x = loud(pcm[:round(seconds * RATE)], level)
        fade = np.minimum(1, np.arange(len(x), 0, -1) / 1600)
        for a, b in gaps or ():
            x[round(a * RATE):round(b * RATE)] = 0
        self.put(x * fade, .05)
        self.latest = self.playing[-1]
        return SimpleNamespace(period=float(np.median(np.diff(beats))), beats=beats + begin, level=level)

    def cut(self):
        """Somebody turns the song off."""
        begin, pcm = self.latest
        pcm[max(0, self.at - begin):] = 0

    def voice(self, row, place, now):
        bearing, metres, _ = place
        x = self.library.load(f"{row['id']}.wav")
        x = x[max(0, round((row["words"][0][1] - .05) * RATE)):]
        self.put(32768 * oaconvolve(x, _echo("home", int(round(bearing / 10)), round(metres, 1))).astype(np.float32))

    def own(self, row, start):
        """Her own voice, which her ears are given, and what is left of it in the room."""
        if "id" not in row:
            return
        x = self.library.load(f"{row['id']}.wav")
        x = x[max(0, round((row["words"][0][1] - .05) * RATE)):]
        self.world.p.policy.offer_room(np.interp(np.arange(0, len(x), 2 / 3), np.arange(len(x)), x).astype(np.float32), start, 24000)
        self.put(loud(x, -24. - float(self.rng.uniform(33, 46))), start - self.world.now + SPEAKER_S)


def ears(house):
    """Play's own, without their process."""
    from tests.test_room_ears import Inline

    out, w = RoomEars(WEIGHTS, late_s=QUICK_LATE_S, loop_s=QUICK_LOOP_S), house.world
    out.process, out.start, out.close = Inline(out), lambda: asyncio.sleep(0), lambda: asyncio.sleep(0)
    heard = out.stops

    def looked_at():
        """The encoder has a second look at what the small net takes for a stop, and is seldom taken in."""
        for halt in heard():
            said = any(abs(e - halt.at) < 1. and word.strip(".,!?…").casefold() in STOP_WORDS for s in w.lately for word, e in zip(s.words, s.ends, strict=True))
            if said or w.ear_rng.random() < .1:
                yield halt._replace(sure=said and w.ear_rng.random() < .75)
    out.stops = lambda: [*looked_at()]
    return out
