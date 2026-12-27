"""Loopy hums a bit of a tune, in her own voice.

    Hummer().hum(tune)     a ``Hummed``

This needs an optional local collection (``assets/sound/hum``, omitted here), with breaths, pauses and afterthoughts. That is
what makes them hers, so one of them is taken whole. It is brought into the song's time, and each of its notes is moved to where the song's
tune is at that moment, if that is near, or else to the nearest note of its key. To do so the voice is taken apart into its single swings,
which are put together again closer or farther apart.
"""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

import numpy as np
import soundfile as sf

from loopy.paths import CHECKOUT_ROOT

RATE = 24000
HUMS = CHECKOUT_ROOT / "assets/sound/hum"
LEVEL = 0.1  # loudness of the loud notes. She speaks with about 0.17
PACE = 0.8, 1.3  # how much slower or faster than she hummed it
FAR, STRETCH = 4.5, 6  # semitones that a note may be moved from where she sang it, and the whole of it before that
SETTLES_S = 0.05  # one note goes over into the next
TIDY = 0.7  # how much of what she was off the beat is taken away
FADE_S = 0.6
HIGH = 67.  # above this her hum begins to squeal
MAJOR, MINOR = (0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10)


class Hummed(NamedTuple):
    samples: np.ndarray  # at 24 kHz, from -1 to 1
    first: float  # seconds until its first beat
    beat: float  # and from beat to beat


class Hum(NamedTuple):
    """One of hers, as she made it up."""

    samples: np.ndarray
    marks: np.ndarray  # where each swing of the voice is, and in between, where there is none, one every 5 ms
    voiced: np.ndarray  # whether it is one
    notes: tuple[tuple[float, float, float], ...]  # (from, until, pitch) in seconds and as MIDI counts them
    beat: float  # seconds from beat to beat, as she hummed it
    first: float  # and when the first was


class Hummer:
    def __init__(self, folder=HUMS, seed=None):
        self.folder, self.rng, self.last = Path(folder), np.random.default_rng(seed), []
        self.available = all((self.folder / f).is_file() for f in ("hums.ogg", "hums.json"))

    @cached_property
    def hums(self):
        voice, _ = sf.read(self.folder / "hums.ogg", dtype="float64")
        return [Hum(voice[r["at"]:r["at"] + r["size"]], np.cumsum(r["marks"]), np.repeat(np.arange(len(r["voiced"])) % 2 == 1, r["voiced"]), tuple(map(tuple, r["notes"])), r["beat"], r["first"])
                for r in json.loads((self.folder / "hums.json").read_text())]

    def hum(self, tune):
        """The one of hers that has to be bent least, and none of the last few."""
        fits = [self._bent(hum, tune) for hum in self.hums]
        k = min(range(len(fits)), key=lambda k: fits[k][0] + 2. * (k in self.last) + self.rng.uniform(0, .5))
        self.last = [*self.last[-5:], k]
        hum, (_, pace, goals) = self.hums[k], fits[k]
        return Hummed(self._sung(hum, pace, goals), hum.first * pace, hum.beat * pace)

    def _bent(self, hum, tune):
        """(how much it takes to fit this hum to the tune, how much longer it is to take, the pitch that each of its notes gets)."""
        pace = min((tune.period * k / hum.beat for k in (.5, 1., 2.)), key=lambda p: abs(np.log2(p)))
        pace = min(PACE[1], max(PACE[0], pace))
        scale = [(tune.home + s) % 12 for s in (MINOR if tune.minor else MAJOR)]
        out = tune.notes[0].pitch % 1
        ends = tune.notes[-1].at
        sung = np.array([p for *_, p in hum.notes])
        beats = np.array([(a - hum.first) * pace / tune.period for a, *_ in hum.notes])
        there = np.array([next((n.pitch for n in reversed(tune.notes) if n.at <= b % ends + .01), tune.notes[0].pitch) for b in np.round(2 * beats) / 2])
        best = (np.inf,)
        for shift in range(-STRETCH, STRETCH + 1):
            goals = []
            for own, pitch in zip(sung + shift, there, strict=True):
                near = pitch + 12 * round((own - pitch) / 12)
                goals.append(near if abs(near - own) < FAR and tune.plain > .3 else min((k + out for k in range(40, 90) if k % 12 in scale), key=lambda q: abs(q - own)))
            goals = np.array(goals)
            cost = np.mean(abs(goals - sung - shift)) + .25 * abs(shift) + .5 * max(0., goals.max() - HIGH) + 4 * abs(np.log2(pace))
            best = min(best, (cost, pace, goals), key=lambda b: b[0])
        return best

    def _sung(self, hum, pace, goals):
        x, marks = hum.samples, hum.marks
        begins, _, sung = (np.array(v) for v in zip(*hum.notes, strict=True))
        # Where each moment of hers goes: longer or shorter as a whole, and the beginnings of the notes nearer to the beat.
        half = (begins - hum.first) / hum.beat * 2
        tidy = begins + TIDY * (np.round(half) - half) * hum.beat / 2
        tidy = np.maximum.accumulate(tidy + 1e-4 * np.arange(len(tidy)))
        was, goes = np.r_[0., begins, len(x) / RATE], pace * np.r_[0., tidy, len(x) / RATE]
        size = round(goes[-1] * RATE)
        at = marks / RATE
        which = np.clip(np.searchsorted(begins - SETTLES_S / 2, at, "right") - 1, 0, len(begins) - 1)
        u = np.clip((at - begins[which]) / SETTLES_S + .5, 0, 1)
        by = goals - sung
        move = by[np.maximum(which - 1, 0)] + (by[which] - by[np.maximum(which - 1, 0)]) * u * u * (3 - 2 * u)
        gaps = np.gradient(marks.astype(float))
        out, t = np.zeros(size + RATE), 0.
        while t < size:
            here = np.interp(t / RATE, goes, was) * RATE
            m = min(int(np.searchsorted(marks, here)), len(marks) - 1)
            m = m - 1 if m and here - marks[m - 1] < marks[m] - here else m
            own = gaps[m]
            half = round(own)
            grain = x[max(0, marks[m] - half):marks[m] + half]
            grain = grain * np.hanning(2 * half + 2)[1:-1][max(0, half - marks[m]):][:len(grain)]
            step = own * 2 ** (-move[m] / 12) if hum.voiced[m] else own
            place = int(t) - min(half, marks[m]) + 1200  # which leaves room before the first
            out[place:place + len(grain)] += grain * step / own
            t += step
        out = out[1200:][:size]
        fade = round(FADE_S * RATE)
        out[-fade:] *= np.linspace(1, 0, fade) ** 1.2
        out[:960] *= np.linspace(0, 1, 960)
        return (out * LEVEL / (np.sqrt(np.mean(out[np.abs(out) > .15 * np.abs(out).max()] ** 2)) + 1e-9)).astype(np.float32)
