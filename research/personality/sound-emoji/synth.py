"""Loopy's tiny instrument: every sound emoji is played on the same few voices.

Nothing here is sampled. Each sound is a list of events on one of four voices,
rendered to mono float audio. The voices are deliberately small and soft so that
a "womp-womp" or a fanfare sounds like a little robot doing an impression of one,
not like a sound-effects CD.

  whistle  pure, breathy, slight vibrato: Loopy's own voice-like sounds
  toot     muted toy-brass/kazoo: stings that are brass in the original
  tick     short pitched wood/marimba pluck: counts, knocks, ticks, sparkles
  puff     filtered noise burst: claps, brushes, shivers, sighs
"""

import numpy as np
from scipy import signal

SR = 48000


def _t(seconds):
    return np.arange(int(seconds * SR)) / SR


def _env(n, attack, release, curve=1.0):
    a, r = max(1, int(attack * SR)), max(1, int(release * SR))
    env = np.ones(n)
    a, r = min(a, n), min(r, n)
    env[:a] = np.linspace(0, 1, a) ** curve
    env[-r:] *= np.linspace(1, 0, r) ** curve
    return env


def _contour(points, seconds):
    """points: [(time_fraction, midi_note), ...] → per-sample frequency in Hz."""
    n = int(seconds * SR)
    xs = np.array([p[0] for p in points]) * (n - 1)
    midi = np.interp(np.arange(n), xs, [p[1] for p in points])
    return 440.0 * 2 ** ((midi - 69) / 12)


def _osc(freq):
    return 2 * np.pi * np.cumsum(freq) / SR


def _lowpass(x, hz):
    sos = signal.butter(2, hz, "low", fs=SR, output="sos")
    return signal.sosfilt(sos, x)


def _bandpass(x, lo, hi):
    sos = signal.butter(2, [lo, hi], "band", fs=SR, output="sos")
    return signal.sosfilt(sos, x)


def whistle(points, seconds, *, vibrato=0.25, breath=0.06, attack=0.03, release=0.08, rng=None):
    rng = rng or np.random.default_rng(1)
    n = int(seconds * SR)
    freq = _contour(points, seconds)
    freq = freq * (1 + 0.006 * vibrato * np.sin(2 * np.pi * 5.5 * _t(seconds)) * np.linspace(0, 1, n))
    ph = _osc(freq)
    tone = np.sin(ph) + 0.12 * np.sin(2 * ph) + 0.04 * np.sin(3 * ph)
    air = _bandpass(rng.standard_normal(n), 1500, 6000) * breath
    return (tone + air) * _env(n, attack, release)


def toot(points, seconds, *, mute=900, attack=0.02, release=0.06, wobble=0.0):
    n = int(seconds * SR)
    freq = _contour(points, seconds)
    if wobble:
        freq = freq * (1 + 0.02 * wobble * np.sin(2 * np.pi * 6 * _t(seconds)))
    ph = _osc(freq)
    saw = sum(np.sin(k * ph) / k for k in range(1, 9))
    buzz = _lowpass(saw, mute) + 0.25 * _bandpass(saw, 900, 1600)  # a nasal, muted bell
    return buzz * _env(n, attack, release)


def tick(midi, seconds=0.18, *, bright=0.4):
    n = int(seconds * SR)
    f = 440.0 * 2 ** ((midi - 69) / 12)
    t = _t(seconds)[:n]
    body = np.sin(2 * np.pi * f * t) * np.exp(-t * 22)
    top = np.sin(2 * np.pi * f * 3.9 * t) * np.exp(-t * 60) * bright
    return (body + top) * _env(n, 0.001, 0.02)


def puff(seconds, lo, hi, *, attack=0.002, release=0.08, decay=0.0, rng=None):
    rng = rng or np.random.default_rng(2)
    n = int(seconds * SR)
    x = _bandpass(rng.standard_normal(n), lo, hi)
    if decay:
        x = x * np.exp(-_t(seconds)[:n] * decay)
    return x * _env(n, attack, release)


def mix(events, seconds):
    """events: [(start_seconds, samples, gain), ...] → one buffer."""
    out = np.zeros(int(seconds * SR) + 1)
    for start, samples, gain in events:
        i = int(start * SR)
        j = min(len(out), i + len(samples))
        out[i:j] += samples[: j - i] * gain
    return out


def small_speaker(x):
    """The one transform applied to everything: a small body, a soft top, no boom."""
    x = _bandpass(x, 220, 7500)
    x = np.tanh(1.4 * x / (np.max(np.abs(x)) + 1e-9)) / np.tanh(1.4)
    room = np.zeros_like(x)
    for delay, gain in ((0.011, 0.18), (0.023, 0.10), (0.037, 0.06)):  # a desk, not a hall
        d = int(delay * SR)
        room[d:] += x[:-d] * gain
    return x + room


def finish(x, *, target_rms_db=-20.0, tail=0.05):
    x = small_speaker(np.asarray(x, dtype=float))
    x = np.concatenate([x, np.zeros(int(tail * SR))])
    fade = int(0.01 * SR)
    x[-fade:] *= np.linspace(1, 0, fade)
    active = x[np.abs(x) > 0.02 * np.max(np.abs(x))]
    rms = np.sqrt(np.mean(active ** 2)) + 1e-12
    x = x * (10 ** (target_rms_db / 20) / rms)
    peak = np.max(np.abs(x))
    return x * (0.89 / peak) if peak > 0.89 else x
