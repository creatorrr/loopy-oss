"""What there is to hum of the last seconds of a song: its tune, as notes in time with it.

    catch(samples, beat, period)    a ``Tune`` of the last bars, or None when nothing in it can be hummed

It is forgiving. Where the tune is not plain it takes a note of the chord that sounds there, near the one before, so that what is hummed is
in key even when it is not the tune. Nothing is kept: whoever calls it throws the sound away.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

RATE = 16000
HOP, WIN = 320, 2048
LOW, HIGH = 55, 88  # the notes, as MIDI counts them, among which a tune is looked for
PARTIALS = 0.85 ** np.arange(5)  # how much each harmonic of a note counts
TUNE_AT, SPREAD = 72.0, 9.0  # about where tunes lie
LEAP, OFF_KEY, STAYS = 0.045, 0.5, 0.25  # what a step of the tune costs for each semitone, a note outside of the key, and what it is worth to stay
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])  # how well each note fits a key, after Krumhansl
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
PLAIN = 0.35  # by so much the tune has to stand out from what else might be it, to be taken for one
LONGEST = 16  # beats that are hummed


class Note(NamedTuple):
    at: float  # beats after it begins
    beats: float
    pitch: float  # as MIDI counts, not always a whole number: the song may be out of tune


class Tune(NamedTuple):
    notes: tuple[Note, ...]
    period: float  # seconds from beat to beat
    home: int  # the note that the key is named after, 0 to 11
    minor: bool
    plain: float  # the share of it that is the song's own tune, and not only a note of the chord


def _spectra(x):
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (WIN // 2, WIN // 2)), WIN)[::HOP]
    power = np.abs(np.fft.rfft(frames * np.hanning(WIN), 2 * WIN, axis=1))
    loud = np.log1p(200 * power / (power.max() + 1e-9))
    smooth = np.apply_along_axis(lambda row: np.convolve(row, np.ones(41) / 41, "same"), 1, loud)
    return np.maximum(loud - smooth, 0)  # only what stands out from its surroundings is a tone


def _strength(loud, pitches, partials):
    """(frames, pitches): how strongly each note sounds, by its harmonics."""
    hz = 440 * 2 ** ((np.asarray(pitches)[:, None] - 69) / 12) * np.arange(1, len(partials) + 1)
    at = hz * 2 * WIN / RATE
    low = np.minimum(at.astype(int), loud.shape[1] - 2)
    part = loud[:, low] * (1 - (at - low)) + loud[:, low + 1] * (at - low)
    return (part * partials * (hz < RATE / 2 - 200)).sum(2)


def catch(samples, beat, period, waltz=False):
    """``samples`` are the last seconds of the song at 16 kHz, -1 to 1, ``beat`` is how many seconds before their end the last beat was."""
    x = np.asarray(samples, np.float64)
    slot = period / 2  # half beats
    many = int((len(x) / RATE - beat) / slot)
    if many < 16 or np.sqrt(np.mean(x * x)) < 1e-4:
        return None
    loud = _spectra(x)
    grid = np.arange(LOW, HIGH + 1)
    tuning = max(np.arange(-0.5, 0.5, 0.1), key=lambda cents: float((_strength(loud, grid + cents, PARTIALS[:1]) ** 2).sum()))
    each = _strength(loud, grid + tuning, PARTIALS)
    chroma = np.array([_strength(loud, np.arange(48 + p, 84, 12) + tuning, PARTIALS[:2]).sum(1) for p in range(12)]).T
    ends = len(x) / RATE - beat - slot * np.arange(many)[::-1]  # when each slot is over. The last ends on the last beat
    at = np.arange(len(loud)) * HOP / RATE
    inside = [(at > end - 0.9 * slot) & (at < end - 0.1 * slot) for end in ends]
    each, chroma = (np.array([rows[i].mean(0) if i.any() else np.zeros(rows.shape[1]) for i in inside]) for rows in (each, chroma))
    home, minor, scale = _key(chroma.sum(0))
    notes, plain = _follow(each, scale, grid)
    bar = 6 if waltz else 8  # half beats
    notes, plain, chroma = _goes_on(notes, plain, chroma, bar)
    out, last = [], None
    for i in range(0, len(notes)):
        chord = {int(p) for p in np.argsort(-chroma[bar // 2 * (i // (bar // 2)):][:bar // 2].sum(0) * (0.3 + scale))[:3]}
        pitch = int(notes[i])
        if plain[i] < PLAIN:  # it could be anything, so it holds the last one if that fits, or goes to the nearest that does
            pitch = min((q for q in range(LOW, HIGH) if q % 12 in chord), key=lambda q: abs(q - (last if last is not None else pitch)))
            if i % 2:
                pitch = last
        out.append(pitch)
        last = pitch
    return Tune(_joined(out, home, minor, tuning), period, home, minor, float(np.mean(np.array(plain) >= PLAIN)))


def _key(chroma):
    """(home, whether it is minor, which of the twelve belong to it)."""
    fit = {(home, minor): np.corrcoef(np.roll(profile, home), chroma)[0, 1] for home in range(12) for minor, profile in ((False, MAJOR), (True, MINOR))}
    home, minor = max(fit, key=fit.get)
    scale = np.zeros(12)
    scale[[(home + s) % 12 for s in ((0, 2, 3, 5, 7, 8, 10) if minor else (0, 2, 4, 5, 7, 9, 11))]] = 1
    return home, minor, scale


def _follow(each, scale, grid):
    """The likeliest way of one tune through the slots, and how plainly each of its notes stands out."""
    score = each / (each.max() + 1e-9)
    prior = -0.5 * ((grid - TUNE_AT) / SPREAD) ** 2 * 0.15 - OFF_KEY * 0.3 * (1 - scale[grid % 12])
    leap = -LEAP * np.minimum(np.abs(grid[:, None] - grid), 12) + STAYS * 0.2 * (grid[:, None] == grid)
    best, came = score[0] + prior, []
    for row in score[1:]:
        ways = best[:, None] + leap
        came.append(ways.argmax(0))
        best = ways.max(0) + row + prior
    way = [int(best.argmax())]
    for back in reversed(came):
        way.append(int(back[way[-1]]))
    way = np.array(way[::-1])
    others = np.array([np.max(np.delete(row, range(max(0, w - 1), min(len(row), w + 2)))) for row, w in zip(score, way, strict=True)])
    mine = score[np.arange(len(way)), way]
    return grid[way], np.clip((mine - 0.8 * others) / (mine + 1e-9) * 2, 0, 1)


def _goes_on(notes, plain, chroma, bar):
    """How the song would have gone on: as it did after the last time that it sounded like now. A song goes round in two, four or eight bars."""
    n, rows = len(notes), chroma / (np.linalg.norm(chroma, axis=1, keepdims=True) + 1e-9)
    alike = {}
    for bars in (2, 4, 8):
        lag = bars * bar
        if n >= 1.5 * lag:
            alike[lag] = float((rows[lag:] * rows[:-lag]).sum(1).mean()) + 0.01 * bars
    lag = max(alike, key=alike.get) if alike else min(n // bar, 2) * bar
    keep = slice(n - lag, n - lag + min(lag, 2 * LONGEST))
    return notes[keep], plain[keep], chroma[keep]


def _joined(pitches, home, minor, tuning):
    """Notes out of half beats. It comes to rest on a note of the home chord."""
    out = []
    for i, pitch in enumerate(pitches):
        if out and pitch == out[-1][2] and out[-1][1] < 2:
            out[-1][1] += 0.5
        else:
            out.append([i / 2, 0.5, pitch])
    rest = {home, (home + 7) % 12, (home + (3 if minor else 4)) % 12}
    last = out[-1][2]
    out.append([len(pitches) / 2, 2.0, min((q for q in range(LOW, HIGH) if q % 12 in rest), key=lambda q: abs(q - last))])
    return tuple(Note(at, beats, pitch + tuning) for at, beats, pitch in out)
