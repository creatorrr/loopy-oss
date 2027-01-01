"""The noises that her body makes: a sneeze, a yawn, a snore, a hiccup, a cough for attention, a whistle to herself and a sigh. ``--body-sounds on``.

    shelf = Shelf.of("marin", seed=0)         what there is of them, in that voice of hers (``assets/sound/body``, an optional local collection, omitted here)
    shelf.lacks                               what is missing of them, in a few words, or "" if she has them all
    shelf.cues(noise, clip)                   [Cue, ..]: which pieces of a take lie where in a movement, in seconds of its clip
    shelf.breath(until)                       the same for one breath of a snore, in seconds from when she begins to breathe in
    laid(cue, begun, rate, soonest)           (samples, when the first of them is heard), or None if it is too late for all of it
    seldom = Seldom(cheers)                   and how often she may, of her own accord
    seldom.may(now, noise), .made(now, noise)

The movement has the clock. A sneeze is three pieces, two breaths in and the burst, and each is put where the head is just then: the breaths where it
goes up and the burst where it comes down, however fast she does it this time. ``motion.aloud`` watches the body and starts them.

They come of their own accord only when nobody speaks and nobody is about to, not into a song, not after somebody has asked for quiet or has stopped
her, not in a sad hour and not at night (``sound.cheers`` knows most of that), and seldom. A movement without its noise is as good as it was before.
"""

from __future__ import annotations

import functools
import itertools
import json
import math
import random
import re
from collections import deque
from pathlib import Path
from typing import NamedTuple

import numpy as np
import soundfile as sf

from loopy.contracts.performance import NOISES
from loopy.paths import CHECKOUT_ROOT

RATE = 24000
FOLDER = CHECKOUT_ROOT / "assets/sound/body"  # in it one folder for each of her voices that has them. ``tools/dev/body_sounds.py`` makes one
FIRST = "marin"  # and whose are taken when hers has none
FILES = "noises.ogg", "noises.json"
WITH = dict(sneeze="sneeze", yawn="yawn", doze="snore", hiccup="hiccup", relief="sigh")  # the movements that bring one. The others are thought of by ``judgment.pastime``
BODILY = re.compile(r"sneez|choo|yawn|snor|hiccup|\bhic\b|cough|throat|ahem|whistl|sigh|exhal|phew|ha+h", re.I)  # what a helper may call one of them
APART_S = 240.  # between two that nobody has asked for, whatever they are
SAME_S = dict(sneeze=1500., yawn=900., snore=1200., hiccup=1500., ahem=1200., whistle=1200., sigh=900.)  # and between two of a kind
MOST = dict(ahem=2)  # so many until she sleeps
STOPPED_S = 60.  # she makes none for so long after somebody has stopped her
LATE_S = dict.fromkeys(NOISES, .1) | dict(ahem=.35)  # a piece may come so much later than it should. Any later and it is left out, but a cough is no sneeze
APART = .03  # seconds of silence between two pieces at the least
ENTERS_S, FADE = .1, round(.03 * RATE)  # a piece whose beginning is too late is taken from its middle on, if its mark is still so far ahead


class Piece(NamedTuple):
    samples: np.ndarray  # at 24 kHz, as loud as it is to be
    mark: float  # seconds into it of the moment that has to meet the movement's


class Cue(NamedTuple):
    """What belongs together: if the last piece cannot come, there is nothing to it."""

    noise: str
    take: str
    pieces: tuple[tuple[float, Piece], ...]  # (second of the clip, or from its start, at which its mark is due, piece)


@functools.cache
def moments(clip):
    """Where in a clip the head does what a noise goes with, in its own seconds. A breath in lifts the head, and out it sinks."""
    up, z, hz = -clip.samples[:, 1], clip.samples[:, 8], (len(clip.samples) - 1) / clip.seconds

    def sinks(top, low):
        """The highest place between these two, and when it lets go of it."""
        top += int(np.argmax(up[top:low + 1]))
        return top, top + max(0, int(np.argmax(up[top:low + 1] < up[top] - .1 * (up[top] - up[low]))) - 1)

    low = int(np.argmin(up))
    top, lets_go = sinks(0, max(low, 1))
    speed, z_speed = np.diff(up), np.diff(z)
    jerk = int(np.argmax(speed))  # where it comes up fastest: she nods off and catches herself
    _, again = sinks(jerk, jerk + 1 + int(np.argmin(up[jerk + 1:])))
    hop = np.r_[False, z_speed > .5 * z_speed.max(), False]
    begins, ends = np.flatnonzero(hop[1:] & ~hop[:-1]), np.flatnonzero(hop[:-1] & ~hop[1:])
    hops = [a + int(np.argmax(z_speed[a:b])) for a, b in zip(begins, ends, strict=True) if b - a > 2]
    at = dict(half=int(np.argmax(up >= .5 * up[top])), lets_go=lets_go, sinks=again,
              rises=low + int(np.argmax(up[low:] >= (up[low] + up[low:].max()) / 2)))
    lifts = [k for k in range(1, lets_go) if up[k - 1] < up[k] >= up[k + 1] and up[k] > .15 * up[top]]
    return {name: k / hz for name, k in at.items()} | dict(lifts=[k / hz for k in lifts], hops=[a / hz for a, b in itertools.zip_longest(hops, hops[1:], fillvalue=math.inf) if b - a > .5 * hz])


class Shelf:
    def __init__(self, folder=FOLDER / FIRST, seed=None):
        self.folder, self.rng, self.last = Path(folder), random.Random(seed), {}

    @classmethod
    def of(cls, voice, seed=None):
        own, first = cls(FOLDER / voice, seed), cls(FOLDER / FIRST, seed)
        return first if own.lacks and not first.lacks else own

    @functools.cached_property
    def lacks(self):
        """She is told that she can make every one of them, so a folder counts only if it has them all. Once this is known they are all read."""
        if missing := [name for name in FILES if not (self.folder / name).is_file()]:
            return " and ".join(missing)
        try:
            takes = self.takes
        except Exception as why:  # half a file, or another one by that name. She starts without it
            return f"a file that can be read ({type(why).__name__})"
        return ", ".join(noise for noise in NOISES if not takes[noise])

    @functools.cached_property
    def takes(self):
        """{noise: {name of a take: {name of a piece: Piece}}}"""
        voice, _ = sf.read(self.folder / "noises.ogg", dtype="float32")
        out = {noise: {} for noise in NOISES}
        for take in json.loads((self.folder / "noises.json").read_text())["takes"]:
            out[take["noise"]][take["name"]] = {name: Piece(voice[at:at + size], mark) for name, (at, size, mark) in take["pieces"].items()}
        return out

    def _pick(self, noise):
        """Any but the last one."""
        names = [name for name in self.takes[noise] if name != self.last.get(noise)] or [*self.takes[noise]]
        self.last[noise] = self.rng.choice(names)
        return self.last[noise], self.takes[noise][self.last[noise]]

    def cues(self, noise, clip):
        if not self.takes[noise]:
            return []
        at = moments(clip)
        if noise == "hiccup":  # one for each hop, and no two alike
            return [Cue(noise, name, ((t, pieces["hic"]),)) for t in at["hops"] for name, pieces in [self._pick(noise)]]
        name, pieces = self._pick(noise)
        if noise == "sneeze":  # the last breath in ends as the head lets go
            due = dict(ah=at["lifts"][-2] if len(at["lifts"]) > 1 else at["lets_go"] - .8, aah=at["lets_go"], choo=at["lets_go"])
        elif noise == "yawn":  # it opens while the head goes up, and dies away as it comes down
            due = dict(yawn=at["half"])
        elif noise == "snore":  # in with a snort as she catches herself, and out as she sinks again
            due = dict(snore=at["sinks"])
        elif noise == "ahem":
            due = dict(ahem=at["rises"])
        elif noise == "whistle":  # once she has looked up
            due = dict(whistle=1.3)
        else:
            due = dict(sigh=at["lets_go"])
        return [Cue(noise, name, tuple((due[part], pieces[part]) for part in due if part in pieces))]

    def breath(self, lasts):
        """One of a snore, for a breath that ``lasts`` so long: in while she rises, and out while she sinks."""
        name, pieces = self._pick("snore")
        return Cue("snore", name, ((.5 * lasts, pieces["snore"]),))


def laid(cue, begun, rate, soonest):
    """(samples, when the first is heard) of what a cue still has, for a clip whose second 0 was at ``begun`` and that plays at ``rate``. A piece that would run into the
    next one comes earlier. One that can no longer be heard in time is left out, and without the last one there is nothing."""
    placed, ends = [], math.inf
    for due, piece in reversed(cue.pieces):
        at, x = min(begun + due / rate - piece.mark, ends - len(piece.samples) / RATE), piece.samples
        if at < soonest and at + piece.mark > soonest + ENTERS_S:  # what leads up to it may begin in the middle
            x = x[round((soonest - at) * RATE):].copy()
            x[:FADE] *= np.linspace(0, 1, FADE, dtype=np.float32)
        elif at < soonest - LATE_S[cue.noise]:
            break
        at = max(at, soonest)
        placed.insert(0, (at, x))
        ends = at - APART
    if not placed:
        return None
    first = placed[0][0]
    out = np.zeros(max(round((at - first) * RATE) + len(x) for at, x in placed), np.float32)
    for at, x in placed:
        out[round((at - first) * RATE):][:len(x)] += x
    return out, first


class Seldom:
    """When she may, if nobody has asked her for it. ``cheers`` knows when somebody wants it quiet, whether it is night, and whether she may be about to answer."""

    def __init__(self, cheers):
        self.cheers, self.stopped = cheers, -math.inf
        self.wake()

    def wake(self):
        self.count, self.times, self.any, self.before = {}, {}, -math.inf, -math.inf  # how often since she woke up, and when each kind, any at all and the one before that was heard last
        self.heard = deque(maxlen=64)  # (when, what, whether somebody had asked for it)

    def may(self, now, noise):
        apart = now - (self.any if noise != "snore" or self.any != self.times.get("yawn") else self.before)  # who yawns and nods off may snore
        return not (self.cheers.quiet(now) or self.cheers.answers(now) or now - self.stopped < STOPPED_S or apart < APART_S
                    or now - self.times.get(noise, -math.inf) < SAME_S[noise] or self.count.get(noise, 0) >= MOST.get(noise, math.inf))

    def made(self, now, noise, asked=False):
        self.heard.append((now, noise, asked))
        self.before, self.any = self.any, now
        self.times[noise] = now
        self.count[noise] = self.count.get(noise, 0) + (not asked)
