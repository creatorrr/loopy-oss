"""Causal 50 Hz hearing from the microphone and Loopy's own playback, in numpy. Play and the gym share it.

Row ``i`` uses audio up to ``(i + 1) * 20`` ms and nothing later. ``loudness`` and ``own`` are raw
levels. Every other column describes the room with Loopy's own voice taken out.
"""

from __future__ import annotations

from collections import deque

import numpy as np

HZ = 50
RATE = 16000
TICK = RATE // HZ
HOP = TICK // 2  # two spectra per tick, so beats are timed to 10 ms
WIN = 512
BANDS = 32
# loudness, own, outside: (dBFS + 60) / 30. onset: mean rise over bands in 10 dB. jump: rise over the
# recent background in 20 dB. music, speech: likelihoods. repeats: earlier onsets that sounded like the
# latest one, 0 when it was new or over a second ago. beat, down: for BeatTracker, two per tick.
SCALARS = ("loudness", "own", "outside", "onset", "jump", "music", "speech", "repeats", "beat_a", "beat_b", "down_a", "down_b")
FEATURES = SCALARS + tuple(f"mel_{i:02d}" for i in range(BANDS))
COL = {name: i for i, name in enumerate(FEATURES)}
FLOOR = 10**-6.5  # below the quietest room measured on the robot


def _filters():
    def mel(f):
        return 2595 * np.log10(1 + f / 700)

    edges = 700 * (10 ** (np.linspace(mel(40), mel(7800), BANDS + 2) / 2595) - 1)
    freq = np.arange(WIN // 2 + 1) * RATE / WIN
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    w = np.clip(np.minimum((freq - lo) / (mid - lo), (hi - freq) / (hi - mid)), 0, None)
    for i, centre in enumerate(edges[1:-1]):  # narrow low bands may fall between two bins
        if w[i].sum() < 0.5:
            w[i, int(round(centre * WIN / RATE))] = 1
    return w.T


HANN = np.hanning(WIN + 1)[:-1]
MEL = _filters() * 2 / HANN.sum() ** 2 / 32768**2  # a full-scale tone reads about 0 dB


def _db(p):
    return 10 * np.log10(p + FLOOR)


class _Echo:
    """Learns how much of Loopy's own voice returns in each band, so that it can be ignored."""

    KEEP = 18  # spectra; covers a speaker delay up to 180 ms

    def __init__(self):
        self.past = deque([np.zeros(BANDS)] * self.KEEP, self.KEEP)
        self.tail = np.zeros(BANDS)
        self.gain = np.full(BANDS, -28.0)  # dB; the canceller on the robot leaves about -33 to -46

    def __call__(self, room, own):
        """The largest echo to expect now, in power per band."""
        self.past.append(own)
        self.tail = np.maximum(np.max(self.past, 0), 0.93 * self.tail)
        if self.tail.max() < 1e-7:
            return np.zeros(BANDS)
        # Follow a high quantile of the ratio. The cap keeps a person talking over Loopy audible.
        voiced = self.tail > 1e-6
        ratio = _db(room) - _db(self.tail)
        self.gain += np.where(voiced, np.where(ratio > self.gain, 0.25, -0.03), 0)
        np.clip(self.gain, -50, -14, self.gain)
        return self.tail * 10 ** ((self.gain + 4) / 10)


class _Repeats:
    """Counts earlier onsets that sound like the newest one."""

    MEMORY_S, SAME = 30.0, 0.86

    def __init__(self):
        self.known, self.count, self.wait, self.last = [], 0.0, 0, -1e9

    def __call__(self, now, mel, before, fresh):
        """``mel`` is this tick's spectrum in dB and ``before`` the background it rose from."""
        if fresh:
            self.wait, self.last, self.shape = 3, now, []
        if self.wait:
            # Answer on the first tick from the attack alone, then settle once 60 ms are in.
            self.wait -= 1
            self.shape.append(np.maximum(mel - before, 0))
            self.count = self._match(now, np.mean(self.shape, 0), len(self.shape), store=not self.wait)
        return self.count if now - self.last < 1.0 else 0.0

    def _match(self, now, shape, ticks, store):
        shape = shape - shape.mean()
        shape = shape / (np.linalg.norm(shape) + 1e-6)
        self.known = [k for k in self.known if now - k["at"] < self.MEMORY_S]
        same = max(self.known, key=lambda k: k[ticks] @ shape, default=None)
        if same is not None and same[ticks] @ shape < self.SAME:
            same = None
        if store:
            whole = np.cumsum(self.shape, 0)
            shapes = {i + 1: (w - w.mean()) / (np.linalg.norm(w - w.mean()) + 1e-6) for i, w in enumerate(whole)}
            if same is None:
                self.known = self.known[-15:] + [dict(shapes, at=now, n=1)]
                return 0.0
            for i, s in shapes.items():
                same[i] = 0.7 * same[i] + 0.3 * s
            same.update(at=now, n=same["n"] + 1)
            return float(same["n"] - 1)
        return float(same["n"]) if same else 0.0


def _sigmoid(x):
    return 0.5 + 0.5 * np.tanh(0.5 * x)  # unlike 1 / (1 + exp(-x)), never overflows float32


class Net:
    """A small recurrent net that gives a few likelihoods for each 10 ms spectrum."""

    def __init__(self, path):
        with np.load(path) as f:
            self.w = {k: f[k].astype(np.float32) for k in f.files}
        self.h = np.zeros(self.w["wh"].shape[1], np.float32)

    def __call__(self, x):
        w, n = self.w, len(self.h)
        a = w["wi"] @ ((x - w["mean"]) * w["scale"]) + w["bi"]
        b = w["wh"] @ self.h + w["bh"]
        reset, keep = _sigmoid(a[: 2 * n] + b[: 2 * n]).reshape(2, n)
        self.h = (1 - keep) * np.tanh(a[2 * n :] + reset * b[2 * n :]) + keep * self.h
        return _sigmoid(w["wo"] @ self.h + w["bo"])


class Hearing:
    """Streaming features. ``push`` takes any amount of audio and returns the ticks it completes.

    ``own_pcm`` is what Loopy sends to its speaker, aligned with the microphone by send time. The
    echo may arrive later than it, never earlier. Both are int16 at 16 kHz and equally long.
    """

    def __init__(self, weights):
        """``weights`` is the net for beat, downbeat, music and speech, or None to do without. If it is two ears in one, the first three come again
        as the other hears them."""
        self.ear = Net(weights) if weights else None
        self.audio = np.zeros((2, WIN - HOP))
        self.pending = np.zeros((2, 0))
        self.echo, self.repeats = _Echo(), _Repeats()
        self.tick = 0
        self.recent = deque(maxlen=2)  # dB spectra of the last 20 ms, the reference for a rise
        self.background = self.slow = None
        self.busy = 0
        self.inputs = ()  # what the net read for the last tick, for another net to read

    def push(self, pcm, own_pcm=None) -> np.ndarray:
        pcm = np.asarray(pcm, float)
        own = np.zeros(len(pcm)) if own_pcm is None else np.asarray(own_pcm, float)
        if len(own) != len(pcm):
            raise ValueError("microphone and playback must be equally long")
        self.pending = np.concatenate([self.pending, np.stack([pcm, own])], 1)
        n = self.pending.shape[1] // TICK
        rows = [self._tick(self.pending[:, i * TICK : (i + 1) * TICK]) for i in range(n)]
        self.pending = self.pending[:, n * TICK :]
        return np.array(rows, np.float32).reshape(n, len(FEATURES))

    def spectra(self, block):
        """Per 10 ms: band power of the room, of what is left without the echo, and the rise in dB."""
        audio = np.concatenate([self.audio, block], 1)
        self.audio = audio[:, TICK:]
        frames = np.stack([audio[:, :WIN], audio[:, HOP : HOP + WIN]])
        power = np.abs(np.fft.rfft(frames * HANN)) ** 2 @ MEL
        out = []
        for room, own in power:
            echo = self.echo(room, own)
            outside = room * np.clip(room / (echo + 1e-12) - 1, 0, 1)
            level = _db(room)
            rise = np.zeros(BANDS)
            if self.tick > 1:
                ref = np.maximum(self.recent[0], _db(echo))
                ref[1:-1] = np.maximum(ref[1:-1], np.maximum(ref[:-2], ref[2:]))  # vibrato is not an onset
                rise = np.clip(level - ref, 0, 30)
            self.recent.append(level)
            out.append((room, own, outside, rise))
            self.masked = echo.sum() > 0.2 * room.sum()
        return out

    def _tick(self, block):
        two = self.spectra(block)
        room, own, outside, _ = two[1]
        mel = _db(outside)
        loud = _db(outside.sum())
        if self.background is None:
            self.background, self.slow = mel.copy(), loud
        rise = max(r.mean() for *_, r in two)
        jump = max(_db(o.sum()) for _, _, o, _ in two) - self.slow
        self.busy = max(0, self.busy - 1)
        fresh = rise > 3.0 and jump > 5.0 and not self.busy
        if fresh:
            self.busy = 6
        repeats = self.repeats(self.tick / HZ, mel, self.background, fresh)
        # A held sound becomes background in about a second; silence restores surprise sooner. While
        # Loopy's own voice hides the room, the room as it was still counts as the background.
        if loud > self.slow or not self.masked:
            self.slow += (loud - self.slow) * (0.02 if loud > self.slow else 0.05)
        if not self.repeats.wait and not self.masked:
            self.background += (mel - self.background) * 0.1
        self.inputs = [self.ear_input(o, r) for _, _, o, r in two]
        heard = [self._heard(x) for x in self.inputs] if self.ear else np.zeros((2, 4))
        self.tick += 1
        (beat_a, down_a, _, _), (beat_b, down_b, music, speech) = heard
        scalars = [(_db(p.sum()) + 60) / 30 for p in (room, own, outside)]
        scalars += [rise / 10, max(jump, 0) / 20, music, speech, repeats, beat_a, beat_b, down_a, down_b]
        return np.concatenate([scalars, (mel + 60) / 30])

    def _heard(self, x):
        """One ear knows songs out of a small loudspeaker and the other bare drums. Whichever hears music more plainly just now has the word on it."""
        out = self.ear(x)
        return (*out[4:], out[3]) if len(out) > 4 and out[6] > out[2] else out[:4]

    @staticmethod
    def ear_input(outside, rise):
        return np.concatenate([_db(outside), rise]).astype(np.float32)


def features(pcm, own_pcm, weights) -> np.ndarray:
    """The whole recording at once: the same code and therefore the same numbers as streaming."""
    return Hearing(weights).push(pcm, own_pcm)
