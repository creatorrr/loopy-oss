"""Synthesised songs and tapped rhythms with exact beat, downbeat and section times.

External recordings come from ``songs.json``, whose beats were annotated offline by ``annotate``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

from .contract import RATE, split_of

MAJOR, MINOR, DORIAN = (0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10), (0, 2, 3, 5, 7, 9, 10)

# Drum patterns are one bar long, one character per step: X accent, x hit, o ghost note.
# "4/4" has 16 steps and four beats, "3/4" 12 steps and three, "6/8" 12 steps and two.
STYLES = {
    "rock": dict(meter="4/4", bpm=(92, 160), scale=(MAJOR, MINOR), bass="eighths", chords="strum",
                 kick=("x...x...x.x.....", "x.......x.x.....", "x..x....x.x...x."), snare=("....X.......X...",),
                 hat=("x.x.x.x.x.x.x.x.", "x...x...x...x..."), keys=("pluck", "organ", "brass")),
    "house": dict(meter="4/4", bpm=(112, 134), scale=(MINOR, DORIAN), bass="offbeat", chords="stab",
                  kick=("X...X...X...X...",), clap=("....x.......x...",), hat=("..x...x...x...x.", "o.x.o.x.o.x.o.xo"),
                  keys=("saw", "epiano", "organ")),
    "hiphop": dict(meter="4/4", bpm=(72, 104), scale=(MINOR, DORIAN), bass="root", chords="sustain", swing16=0.58,
                   kick=("X..x..x...x.....", "X......x..x..x..", "X.x.......x....."), snare=("....X.......X..o",),
                   hat=("x.x.x.x.x.x.x.x.", "x.xxx.x.x.xxx.x."), keys=("epiano", "piano", "strings")),
    "funk": dict(meter="4/4", bpm=(92, 122), scale=(DORIAN, MINOR), bass="funk", chords="scratch", swing16=0.54,
                 kick=("X..x..x...x..x..", "X.x...x..x......"), snare=("....X..o.o..X..o",),
                 hat=("xoxoxoxoxoxoxoxo", "x.xxx.xxx.xxx.xx"), keys=("epiano", "pluck", "brass")),
    "reggae": dict(meter="4/4", bpm=(66, 98), scale=(MAJOR, MINOR), bass="melodic", chords="skank", swing=0.56,
                   kick=("........X.......", "X.......X......."), rim=("........x.......",),
                   hat=("x.x.x.x.x.x.x.x.",), keys=("organ", "pluck")),
    "latin": dict(meter="4/4", bpm=(88, 128), scale=(MINOR, MAJOR), bass="tresillo", chords="montuno",
                  kick=("X...x...X...x...",), rim=("x..x..x...x.x...", "..x.x...x..x..x."), conga=("o.x.o.xxo.x.o.xx",),
                  shaker=("x.oxx.oxx.oxx.ox",), keys=("piano", "pluck", "brass")),
    "dnb": dict(meter="4/4", bpm=(150, 178), scale=(MINOR,), bass="root", chords="sustain",
                kick=("X.........x.....", "X.x.......x....."), snare=("....X.......X...",), hat=("x.x.x.xox.x.x.xo",),
                keys=("strings", "saw", "bell")),
    "swing": dict(meter="4/4", bpm=(104, 180), scale=(MAJOR, DORIAN), bass="walking", chords="comp", swing=0.65,
                  kick=("o...o...o...o...",), ride=("x...x.x.x...x.x.",), hat=("....x.......x...",),
                  keys=("piano", "brass", "epiano")),
    "march": dict(meter="4/4", bpm=(100, 126), scale=(MAJOR,), bass="oompah", chords="offbeats",
                  kick=("X.......X.......",), snare=("..xx..x...xx..x.", "x..xx.x.x..xx.x."), cymbal=("....x.......x...",),
                  keys=("brass", "flute")),
    "waltz": dict(meter="3/4", bpm=(84, 180), scale=(MAJOR, MINOR), bass="root", chords="oompahpah",
                  kick=("X...........",), rim=("....x...x...",), hat=("....x...x...", "x.x.x.x.x.x."),
                  keys=("piano", "strings", "accordion")),
    "sixeight": dict(meter="6/8", bpm=(60, 100), scale=(MAJOR, MINOR), bass="root", chords="arpeggio",
                     kick=("X.........x.", "X..........."), snare=("......X.....",), hat=("x.x.x.x.x.x.",),
                     keys=("pluck", "piano", "organ")),
    "jig": dict(meter="6/8", bpm=(100, 132), scale=(MAJOR, DORIAN), bass="oompah", chords="strum",
                kick=("X.....x.....",), tamb=("x...o.x...o.", "x.o.x.x.o.x."), keys=("accordion", "pluck", "flute")),
    "ballad": dict(meter="4/4", bpm=(60, 84), scale=(MAJOR, MINOR), bass="root", chords="arpeggio",
                   kick=("X.........x.....",), rim=("........x.......",), hat=("x...x...x...x...",),
                   keys=("piano", "epiano", "strings")),
    "solo": dict(meter="4/4", bpm=(64, 126), scale=(MAJOR, MINOR, DORIAN), bass="root", chords="arpeggio",
                 keys=("piano", "pluck", "bell", "epiano")),
    "solowaltz": dict(meter="3/4", bpm=(76, 150), scale=(MAJOR, MINOR), bass="root", chords="oompahpah",
                      keys=("piano", "accordion", "bell")),
    "claps": dict(meter="4/4", bpm=(84, 140), scale=(MAJOR,), bass=None, chords=None,
                  clap=("X...X...X...X...", "....X.......X...", "X...X...X.x.X..."), keys=("whistle", "vox")),
}
WEIGHT = dict(solo=0.7, solowaltz=0.5, claps=0.5, waltz=1.5, sixeight=1.5)
STEPS = {"4/4": (4, 4), "3/4": (3, 4), "6/8": (2, 6)}  # beats per bar, steps per beat
PROGRESSIONS = ((0, 4, 5, 3), (5, 3, 0, 4), (0, 5, 3, 4), (1, 4, 0, 0), (0, 3, 4, 3), (0, 5, 2, 6),
                (0, 6, 5, 4), (0, 3, 0, 4), (0, 2, 3, 4), (0, 0, 3, 3))
LEADS = ("lead", "flute", "bell", "vox", "whistle", "brass", "pluck", "piano", "epiano")
SECTIONS = {  # which layers sound, and how loud the section is
    "intro": ("chords hat", 0.6), "verse": ("drums bass chords melody", 0.8),
    "chorus": ("drums bass chords melody pad", 1.0), "break": ("chords melody", 0.55),
    "stop": ("", 0.0), "build": ("roll chords pad", 0.7), "drop": ("drums bass chords pad crash", 1.1),
    "percussion": ("drums", 0.8),
}
FOLLOW = {
    "intro": ("verse", "chorus"), "verse": ("chorus", "break", "verse", "build"),
    "chorus": ("verse", "break", "stop", "percussion", "build"), "break": ("chorus", "build", "drop"),
    "stop": ("drop", "chorus"), "build": ("drop",), "drop": ("verse", "break", "chorus"),
    "percussion": ("chorus", "drop"),
}


@dataclass
class Song:
    name: str
    split: str
    pcm: np.ndarray  # float32 mono at RATE
    beats: np.ndarray  # seconds
    downbeats: np.ndarray
    sections: list[tuple[float, str]] = field(default_factory=list)
    style: str = ""
    meter: str = "4/4"


def rng_of(name):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big"))


# Instruments ---------------------------------------------------------------------------------


def _env(n, attack, release):
    e = np.ones(n)
    a, r = min(n, max(1, int(attack * RATE))), min(n, max(1, int(release * RATE)))
    e[:a] = np.linspace(0, 1, a)
    e[-r:] *= np.linspace(1, 0, r)
    return e


def _partials(f, t, amps, decay=0.0, stretch=0.0):
    """Band-limited harmonic sum. ``decay`` is per harmonic, ``stretch`` is string stiffness."""
    y = np.zeros_like(t)
    for k, a in enumerate(amps, 1):
        fk = f * k * np.sqrt(1 + stretch * k * k)
        if fk < 0.47 * RATE and a:
            y += a * np.sin(2 * np.pi * fk * t + 0.7 * k) * np.exp(-decay * (0.5 + k / 2) * t)
    return y


_VOWEL = ((730, 90), (1090, 110), (2440, 160))


@lru_cache(maxsize=1024)
def tone(timbre, midi, ms):
    """One note at unit level. Cached because songs repeat notes."""
    f, n = 440 * 2 ** ((midi - 69) / 12), max(64, int(ms * RATE / 1000))
    noise = np.random.default_rng(midi * 7 + 1).standard_normal
    saw = 1 / np.arange(1, 25)
    if timbre in ("piano", "epiano", "bell", "pluck"):  # these ring past the key release
        n += int(0.25 * RATE)
    t = np.arange(n) / RATE
    vibrato = t + 0.0009 * np.sin(2 * np.pi * 5.3 * t) * np.minimum(t * 3, 1) * 0.5
    if timbre == "piano":
        y = _partials(f, t, saw[:14] ** 1.2, 2.0 + midi / 40, 4e-4) * _env(n, 0.002, 0.15)
    elif timbre == "epiano":
        y = np.sin(2 * np.pi * f * t + 1.6 * np.exp(-6 * t) * np.sin(2 * np.pi * f * t)
                   + 0.3 * np.exp(-25 * t) * np.sin(14 * np.pi * f * t)) * np.exp(-2.2 * t) * _env(n, 0.003, 0.12)
    elif timbre == "organ":
        y = _partials(f, t, (1, 0.7, 0.5, 0.35, 0, 0.25, 0, 0.2)) * _env(n, 0.012, 0.04) * 0.6
    elif timbre in ("strings", "saw"):
        y = sum(_partials(f * c, t, saw[:18] ** (1.25 if timbre == "strings" else 1.0)) for c in (0.995, 1.0, 1.006))
        y *= _env(n, *((0.09, 0.12) if timbre == "strings" else (0.006, 0.06))) * 0.4
    elif timbre == "accordion":
        y = sum(_partials(f * c, t, saw[:16] ** 0.9) for c in (1.0, 1.008)) * _env(n, 0.03, 0.05) * 0.45
    elif timbre == "pluck":
        lag = max(2, int(round(RATE / f)))
        x = np.zeros(n)
        x[:lag] = np.convolve(noise(lag), np.ones(3) / 3, "same")
        a = np.zeros(lag + 2)
        a[0], a[lag], a[lag + 1] = 1, -0.498, -0.498
        y = lfilter([1], a, x) * _env(n, 0.001, 0.08)
    elif timbre == "brass":
        y = _partials(f, vibrato, saw[:16] ** (0.8)) * _env(n, 0.035, 0.06) * 0.7
    elif timbre == "lead":
        y = _partials(f, vibrato, [1 / k if k % 2 else 0.15 / k for k in range(1, 18)]) * _env(n, 0.008, 0.05)
    elif timbre == "flute":
        y = (_partials(f, vibrato, (1, 0.35, 0.12)) + 0.05 * noise(n)) * _env(n, 0.04, 0.06)
    elif timbre == "whistle":
        y = (np.sin(2 * np.pi * 2 * f * vibrato) + 0.03 * noise(n)) * _env(n, 0.03, 0.05)
    elif timbre == "bell":
        y = sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-d * t)
                for r, a, d in ((1, 1, 2.5), (2.76, 0.6, 4), (5.4, 0.3, 7), (8.9, 0.12, 12)) if f * r < 0.47 * RATE)
        y = y * _env(n, 0.001, 0.1)
    elif timbre == "vox":
        k = np.arange(1, 1 + min(40, int(0.45 * RATE / f)))
        shape = sum(np.exp(-0.5 * ((f * k - c) / (2 * w)) ** 2) for c, w in _VOWEL) + 0.03
        y = _partials(f, vibrato, shape / np.sqrt(k)) * _env(n, 0.05, 0.08)
    elif timbre == "subbass":
        y = np.tanh(1.8 * np.sin(2 * np.pi * f * t)) * _env(n, 0.006, 0.04)
    elif timbre == "sawbass":
        y = _partials(f, t, saw[:12] ** 1.4, 1.5) * _env(n, 0.004, 0.04)
    else:
        raise ValueError(f"unknown timbre {timbre}")
    return (y / (np.sqrt(np.mean(y[: RATE // 4] ** 2)) + 1e-9)).astype(np.float32)


def _band(x, lo, hi):
    return sosfilt(butter(2, (lo, hi), "bandpass", fs=RATE, output="sos"), x)


def drum_kit(rng):
    """One-shot drums whose tuning, length and brightness differ from song to song."""
    def t(s):
        return np.arange(int(s * RATE)) / RATE

    def noise(s, lo, hi, tau, attack=0.0005):
        x = t(s)
        return _band(rng.standard_normal(len(x)), lo, hi) * np.exp(-x / tau) * np.minimum(x / attack, 1)

    u = rng.uniform
    x = t(0.4)
    sweep = u(42, 62) * x + u(1.5, 5) * (1 - np.exp(-x * u(25, 45)))
    kick = np.sin(2 * np.pi * sweep) * np.exp(-x / u(0.07, 0.16)) + 0.25 * np.exp(-x / 0.003) * rng.standard_normal(len(x))
    s = t(0.3)
    body = np.sin(2 * np.pi * u(170, 240) * s) * np.exp(-s / u(0.03, 0.07))
    snare = 0.6 * body + noise(0.3, u(600, 1500), 7000, u(0.05, 0.13)) * 1.6
    clap = sum(np.pad(noise(0.25, 800, u(2500, 5000), 0.012 if i < 2 else u(0.05, 0.1)), (d, 0))[: int(0.25 * RATE)]
               for i, d in enumerate((0, 170, 340)))
    conga = np.sin(2 * np.pi * u(180, 320) * s) * np.exp(-s / 0.07)
    rim = (np.sin(2 * np.pi * u(900, 1900) * s) + np.sin(2 * np.pi * 2500 * s)) * np.exp(-s / 0.012)
    ring = sum(np.sin(2 * np.pi * u(3000, 7500) * t(0.9)) for _ in range(6)) / 3
    kit = dict(
        kick=kick * 1.5, snare=snare, clap=clap * 2, conga=conga, rim=rim * 0.7,
        hat=noise(0.12, 5500, 7800, u(0.015, 0.05)) * 1.1, shaker=noise(0.1, 4000, 7500, 0.03, 0.015) * 0.7,
        tamb=noise(0.2, 4500, 7800, 0.06) * 0.9, ride=(ring * 0.2 + noise(0.9, 4500, 7800, 0.2)) * np.exp(-t(0.9) / 0.25) * 0.6,
        cymbal=noise(0.8, 3500, 7800, 0.25) * 0.8, crash=noise(1.6, 2500, 7800, 0.5) * 1.2,
    )
    return {k: v.astype(np.float32) for k, v in kit.items()}


# Composition ---------------------------------------------------------------------------------


def _form(rng, bars, plain):
    """Section labels, one per bar, plus the bar where each section starts."""
    label, plan = str(rng.choice(["intro", "verse", "chorus"], p=[0.4, 0.35, 0.25])), []
    while len(plan) < bars:
        length = {"stop": 1, "build": 2, "intro": int(rng.choice([2, 4])), "break": int(rng.choice([2, 4]))}.get(label, int(rng.choice([4, 8])))
        plan += [(label, i == 0, i == length - 1) for i in range(length)]
        label = str(rng.choice([x for x in FOLLOW[label] if not (plain and x in ("percussion", "build"))]))
    return plan[:bars]


def _tempo_map(rng, bpm, bars, per_bar):
    """BPM for every beat. A third of the songs change tempo, at a barline or gradually."""
    n = bars * per_bar + 1
    curve = np.full(n, float(bpm))
    kind = rng.choice(["steady", "jump", "ramp"], p=[0.67, 0.18, 0.15])
    at = per_bar * int(rng.integers(max(1, bars // 4), max(2, bars // 2 + 1)))
    if kind != "steady" and at < n:
        new = np.clip(bpm * rng.choice([0.75, 0.84, 1.12, 1.2, 1.33]), 60, 180)
        width = 1 if kind == "jump" else 4 * per_bar
        curve[at:] = new + (bpm - new) * np.clip(1 - np.arange(n - at) / width, 0, 1) * (kind == "ramp")
    return curve, (at if kind != "steady" and at < n else None)


def _motif(rng, steps, per_beat):
    """A one-bar rhythm of (step, length) pairs that favours beats."""
    grid = per_beat // 2 if rng.random() < 0.75 else 1
    slots = np.arange(0, steps, grid)
    weight = np.where(slots % per_beat == 0, 0.85, 0.42 if grid > 1 else 0.3)
    on = slots[rng.random(len(slots)) < weight * rng.uniform(0.6, 1.1)]
    ends = np.append(on[1:], steps)
    return [(int(a), int(min(b - a, 2 * per_beat))) for a, b in zip(on, ends, strict=False)]  # a motif may be empty


def _bass_steps(kind, steps, per_beat, rng):
    if kind is None:
        return ()
    table = {
        "eighths": [(s, 0, per_beat // 2) for s in range(0, steps, per_beat // 2)],
        "offbeat": [(s + per_beat // 2, 0, per_beat // 2) for s in range(0, steps, per_beat)],
        "root": [(0, 0, steps - 2)] + ([(steps - per_beat // 2, 4, per_beat // 2)] if rng.random() < 0.5 else []),
        "funk": [(0, 0, 3), (3, 0, 2), (6, 7, 2), (10, 0, 2), (13, 4, 2)],
        "melodic": [(0, 0, 4), (6, 2, 2), (8, 4, 4), (12, 0, 3)],
        "tresillo": [(0, 0, 5), (6, 4, 5), (12, 0, 4)],
        "walking": [(s * per_beat, d, per_beat - 1) for s, d in enumerate((0, 2, 4, 5))],
        "oompah": [(s, 0 if i % 2 == 0 else 4, per_beat // 2) for i, s in enumerate(range(0, steps, per_beat if steps == 16 else 6))],
    }
    return table[kind]


def _chord_steps(kind, steps, per_beat, rng):
    if kind is None:
        return ()
    half = per_beat // 2
    table = {
        "sustain": [(0, steps)], "stab": [(0, 2), (3, 2), (6, 2), (10, 3)], "scratch": [(2, 1), (6, 1), (7, 1), (11, 1), (14, 1)],
        "strum": [(s, half + 1) for s in range(0, steps, half)], "skank": [(s + half, 1) for s in range(0, steps, per_beat)],
        "montuno": [(0, 2), (3, 2), (6, 2), (8, 2), (11, 2), (14, 2)], "comp": [(6, 2), (14, 1)] if rng.random() < 0.5 else [(0, 2), (6, 3)],
        "offbeats": [(s + half, 2) for s in range(0, steps, per_beat)], "oompahpah": [(s, 3) for s in range(per_beat, steps, per_beat)],
        "arpeggio": [(s, half + 2) for s in range(0, steps, half)],
    }
    return table[kind]


def compose(name: str, seconds: float = 40.0) -> Song:
    """The song that belongs to this name. The same name always gives the same audio."""
    rng = rng_of("music:" + name)
    styles = list(STYLES)
    p = np.array([WEIGHT.get(s, 1.0) for s in styles])
    style = str(rng.choice(styles, p=p / p.sum()))
    spec = STYLES[style]
    per_bar, per_beat = STEPS[spec["meter"]]
    steps = per_bar * per_beat
    bpm = float(rng.uniform(*spec["bpm"]))
    bars = int(np.ceil(1.34 * seconds * bpm / 60 / per_bar)) + 2  # enough even if the song speeds up
    curve, change = _tempo_map(rng, bpm, bars, per_bar)
    lead_in = float(rng.uniform(0.05, 0.4))
    beats = lead_in + np.concatenate([[0], np.cumsum(60 / curve[:-1])])
    plain = "kick" not in spec
    plan = _form(rng, bars, plain)
    size = int((beats[-1] + 3) * RATE)
    mix = np.zeros(size)
    kit, loose = drum_kit(rng), rng.uniform(0.001, 0.007)
    swing, swing16 = spec.get("swing", 0.5), spec.get("swing16", 0.5)
    if swing == 0.5 and per_beat == 4 and rng.random() < 0.15:
        swing = float(rng.uniform(0.58, 0.66))

    def when(bar, step):
        i, r = divmod(step, per_beat)
        u = r / per_beat
        if per_beat == 4:
            u = {0: 0.0, 1: swing * swing16, 2: swing, 3: swing + (1 - swing) * swing16}[r]
        j = min(bar * per_bar + i, len(beats) - 2)
        return beats[j] + u * (beats[j + 1] - beats[j]) + rng.normal(0, loose)

    def put(at, sound, gain):
        a = max(0, int(at * RATE))
        b = min(size, a + len(sound))
        if b > a:
            mix[a:b] += gain * sound[: b - a]

    scale = spec["scale"][rng.integers(len(spec["scale"]))]
    tonic, progression = int(rng.integers(48, 60)), PROGRESSIONS[rng.integers(len(PROGRESSIONS))]

    def pitch(degree):
        return tonic + 12 * (degree // 7) + scale[degree % 7]

    keys = str(rng.choice(spec["keys"]))
    lead = str(rng.choice([x for x in LEADS if x != keys]))
    bass = str(rng.choice(["subbass", "sawbass", "pluck"]))
    level = dict(drums=rng.uniform(0.35, 0.7), bass=rng.uniform(0.12, 0.24), chords=rng.uniform(0.04, 0.09),
                 melody=rng.uniform(0.08, 0.17), pad=rng.uniform(0.02, 0.05))
    if plain and spec["chords"]:
        level["chords"] *= 2
    parts = {k: str(rng.choice(spec[k])) for k in ("kick", "snare", "clap", "hat", "ride", "rim", "conga", "shaker", "tamb", "cymbal") if k in spec}
    motifs = [_motif(rng, steps, per_beat) for _ in range(3)]
    walks = [np.cumsum(rng.choice([-2, -1, -1, 0, 1, 1, 2], size=24)) for _ in range(3)]
    order = ((0, 1, 0, 2), (0, 0, 1, 2), (0, 1, 2, 1))[rng.integers(3)]
    bass_line, comping = _bass_steps(spec["bass"], steps, per_beat, rng), _chord_steps(spec["chords"], steps, per_beat, rng)
    fill = [s for s in range(steps - per_beat, steps)]

    for bar, (label, first, last) in enumerate(plan):
        layers, energy = SECTIONS[label]
        layers = layers.split()
        root = progression[bar % 4]
        step_s = (beats[min((bar + 1) * per_bar, len(beats) - 1)] - beats[bar * per_bar]) / steps

        def note(timbre, midi, length, step_s=step_s):
            return tone(timbre, int(midi), int(1000 * length * step_s / 10) * 10 + 10)

        for part, pattern in parts.items():
            if "drums" not in layers and not (part == "hat" and "hat" in layers):
                continue
            for s, c in enumerate(pattern):
                if c != "." and not (last and s in fill and part in ("hat", "snare")):
                    gain = {"X": 1.0, "x": 0.75, "o": 0.3}[c] * rng.uniform(0.85, 1.1)
                    put(when(bar, s), kit[part], level["drums"] * energy * gain)
        if "drums" in layers and last and "snare" in parts:
            for s in fill:
                put(when(bar, s), kit["snare" if s % 2 else "conga"], level["drums"] * rng.uniform(0.4, 0.8))
        if "roll" in layers:
            for s in range(0, steps, 1 if last else 2):
                put(when(bar, s), kit["snare"], level["drums"] * (0.25 + 0.5 * (s / steps + last) / 2))
        if first and ("crash" in layers or (label == "chorus" and not plain)):
            put(when(bar, 0), kit["crash"], level["drums"] * 0.8)
        if "bass" in layers:
            for s, degree, length in bass_line:
                put(when(bar, s), note(bass, pitch(root + degree) - 24 + 12 * (bass == "pluck"), length), level["bass"] * energy)
        if "chords" in layers:
            voices = [pitch(root + d) for d in (0, 2, 4)]
            for i, (s, length) in enumerate(comping):
                chosen = [voices[(0, 1, 2, 1)[i % 4]] + 12 * (i % 8 >= 4)] if spec["chords"] == "arpeggio" else voices
                at = when(bar, s)
                for j, midi in enumerate(chosen):
                    delay = 0.008 * j if spec["chords"] == "strum" else 0.0
                    put(at + delay, note(keys, midi, length), level["chords"] * energy * (1.8 if len(chosen) == 1 else 1) * rng.uniform(0.8, 1.1))
        if "pad" in layers and not plain:
            for d in (0, 2, 4):
                put(when(bar, 0), note("strings", pitch(root + d) + 12, steps), level["pad"] * energy)
        if "melody" in layers:
            which = order[bar % 4]
            for i, (s, length) in enumerate(motifs[which]):
                degree = 7 + int(np.clip(walks[which][i], -5, 7))
                if s % per_beat == 0:  # strong beats land on the chord
                    degree += min((root + d + o - degree for d in (0, 2, 4) for o in (-7, 0, 7, 14)), key=abs)
                put(when(bar, s), note(lead, pitch(degree) + 12 * (lead != "whistle"), length), level["melody"] * energy)

    sections = [(float(beats[b * per_bar]), label) for b, (label, first, _) in enumerate(plan) if first]
    if change is not None:
        sections.append((float(beats[change]), "tempo_change"))
    ending = str(rng.choice(["cut", "fade", "ring"], p=[0.4, 0.35, 0.25]))
    end = float(seconds)
    t = np.arange(size) / RATE
    if ending == "fade":
        length = float(rng.uniform(min(3, seconds / 3), min(8, seconds / 2)))
        mix *= np.clip((end - t) / length, 0, 1) ** 1.5
        sections.append((end - length, "fade"))
    else:
        mix *= np.clip((end - t) / (0.02 if ending == "cut" else 0.8), 0, 1)
    keep = beats < end
    beats = beats[keep]
    mix = _room(mix[: int(end * RATE)], rng)
    mix = np.tanh(1.2 * mix * 0.16 / (np.sqrt(np.mean(mix**2)) + 1e-9)).astype(np.float32)
    return Song(name, split_of(name), mix, beats, beats[::per_bar], sorted(sections), style, spec["meter"])


def _room(x, rng):
    """A touch of production reverb and tone, so mixes do not share one spectrum."""
    wet = x.copy()
    for delay, gain in ((0.031, 0.5), (0.043, 0.42), (0.057, 0.35)):
        a = np.zeros(int(delay * RATE) + 1)
        a[0], a[-1] = 1, -gain
        wet = lfilter([1], a, wet) * 0.8
    y = x + rng.uniform(0.02, 0.2) * wet
    tilt = rng.uniform(-0.35, 0.35)
    return lfilter([1, -max(tilt, 0)], [1, min(tilt, 0)], y)


def rhythm(name: str, taps: int | None = None) -> Song:
    """A short clapped or knocked rhythm to copy. ``beats`` holds the exact time of every tap."""
    rng = rng_of("rhythm:" + name)
    unit = 60 / rng.uniform(80, 140) / 2
    gaps = rng.choice([1, 1, 2, 2, 3], size=(taps or int(rng.integers(3, 8))) - 1)
    times = 0.05 + np.concatenate([[0], np.cumsum(gaps)]) * unit + rng.normal(0, 0.006, len(gaps) + 1)
    kit, part = drum_kit(rng), str(rng.choice(["clap", "rim", "conga"]))
    x = np.zeros(int((times[-1] + 0.6) * RATE))
    for at in times:
        a = max(0, int(at * RATE))
        x[a : a + len(kit[part])] += kit[part][: len(x) - a] * rng.uniform(0.75, 1)
    return Song(name, split_of(name), (0.7 * x / np.abs(x).max()).astype(np.float32), times, times[:1], [], part, "")


def names(split: str, n: int, prefix: str = "tune") -> list[str]:
    """The first ``n`` synthetic song names that belong to a split."""
    out, i = [], 0
    while len(out) < n:
        if split_of(f"{prefix}-{i:05d}") == split:
            out.append(f"{prefix}-{i:05d}")
        i += 1
    return out


# External recordings -------------------------------------------------------------------------

# The same recording appears under several names. The title decides the split.
SAME = {
    "michael-jackson-thriller-official-video-shortene": "michael-jackson-thriller", "queen-we-will-rock-you-official": "queen-we-will-rock-you",
    "spice-girls-wanabee": "spice-girls", "happy-birthday-flute-2": "happy-birthday", "joyeux-anniversaire-la-chorale-des-minions": "happy-birthday",
    "pirates-song-2": "pirates-song", "attention-2": "attention-1", "attention-3": "attention-1",
}
# Made for these robots. The rest are mostly commercial recordings that a dataset uploader
# labelled Apache-2.0, so they may score the tracker but never enter training.
OWN = {
    "720p-in-the-dark", "ghosts-in-my-code", "little-giant", "little-robot-level-up", "reachy-halloween", "reachy-many-me",
    "reachy-s-grove", "yo-it-s-your-boy-reachy-mini",
}


LIBROSA_LATE = 0.027  # its beats trail the exact beats of 200 synthetic songs by this much


def _note(path: Path) -> dict:
    """What a generated song says about itself: its split and the tempo it was asked for."""
    note = path.with_suffix(".json")
    row = json.loads(note.read_text()) if note.exists() else {}
    return row if "asked_bpm" in row else {}


def song_split(path: Path) -> str:
    if note := _note(path):
        return note["split"]
    split = split_of(SAME.get(path.stem, path.stem))
    return "dev" if split == "train" and path.stem not in OWN else split


def reference_beats(path, bpm=120.0):
    """Offline beats from the whole file, so never a model input. Returns tempo, beats and clarity."""
    import librosa

    y, sr = librosa.load(path, sr=22050, mono=True)
    envelope = librosa.onset.onset_strength(y=y, sr=sr, hop_length=256)
    tempo, frames = librosa.beat.beat_track(onset_envelope=envelope, sr=sr, hop_length=256, start_bpm=bpm)
    beats = librosa.frames_to_time(frames, sr=sr, hop_length=256) - LIBROSA_LATE
    # How far beats stand above the rest of the envelope. Low values mean the reference is a guess.
    clear = float(envelope[frames].mean() / (envelope.mean() + 1e-9)) if len(frames) else 0.0
    return float(np.atleast_1d(tempo)[0]), beats[beats > 0], clear


def annotate(paths, out: Path):
    """Write 16 kHz copies of external songs and ``songs.json`` with their reference beats."""
    from scipy.io import wavfile

    from .soundscape import read_mono

    (out / "songs").mkdir(parents=True, exist_ok=True)
    table = out / "songs.json"
    rows = json.loads(table.read_text()) if table.exists() else {}
    for path in map(Path, paths):
        x = read_mono(path)
        note = _note(path)
        tempo, beats, clear = reference_beats(path, note.get("asked_bpm", 120.0))
        wavfile.write(out / f"songs/{path.stem}.wav", RATE, np.rint(np.clip(x, -1, 1) * 32767).astype(np.int16))
        rows[path.stem] = dict(split=song_split(path), seconds=round(len(x) / RATE, 2), bpm=round(tempo, 2),
                               clear=round(clear, 2), generated=path.stem in OWN or bool(note),
                               beats=np.round(beats, 3).tolist())
        print(path.stem, {k: v for k, v in rows[path.stem].items() if k != "beats"}, flush=True)
    table.write_text(json.dumps(rows, indent=0))


def external(stem: str, root: Path) -> Song:
    from .soundscape import read_mono

    row = json.loads((Path(root) / "songs.json").read_text())[stem]
    # Downbeats are unknown for external songs.
    return Song(stem, row["split"], read_mono(Path(root) / f"songs/{stem}.wav"), np.array(row["beats"]), np.array([]), [], "external", "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("songs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    annotate(args.songs, args.out)
