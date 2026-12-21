"""Waveform timing for attended recordings: levels, onsets, offsets and hand labels.

Used on host-clocked recordings (capture.py) by E00/E04/E06. Pure NumPy over a
mono float signal; nothing here opens a device or writes audio anywhere.

Resolution. The envelope is RMS over ``win_ms`` windows every ``hop_ms``,
stamped at the window centre, and a crossing is interpolated between frames.
A crossing is still quantized by the hop and smeared by the window: a loud
onset crosses as soon as the window touches it (up to half a window early), a
marginal one only once the window is mostly filled. ``onset_uncertainty_ms``
(hop/2 + one window; 12.5 ms at the defaults) is the bound this code claims
for onsets and offsets. It excludes the capture path's latency (capture.py
sidecar, E00 calibration) and any labelling error by the operator.

Levels are dBFS of RMS relative to a full-scale square wave (a full-scale sine
reads -3 dBFS). The default threshold is the recording's noise floor (a low
percentile of the envelope) plus ``rise_db``; pass ``threshold_db`` when most
of the recording is sound, or when a close mic must ignore a quieter voice.
"""
from __future__ import annotations

import math
import re
import warnings
import wave
from pathlib import Path

import numpy as np

HOP_MS = 5.0
WIN_MS = 10.0
FLOOR_PERCENTILE = 10.0
SILENT_DB = -120.0


def onset_uncertainty_ms(hop_ms: float = HOP_MS, win_ms: float = WIN_MS) -> float:
    """Claimed bound on an onset/offset time from this module: hop/2 + one window."""
    return hop_ms / 2 + win_ms


ONSET_UNCERTAINTY_MS = onset_uncertainty_ms()


def load_wav(path) -> tuple[np.ndarray, int]:
    """Any PCM (8/16/24/32-bit) or float WAV to float32 mono in [-1, 1], downmixing channels."""
    path = Path(path)
    try:
        with wave.open(str(path), "rb") as w:
            rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            raw = w.readframes(w.getnframes())
        if width == 1:
            data = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
        elif width == 2:
            data = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
        elif width == 3:
            b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
            ints = (b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)) << 8  # sign via the top byte
            data = ints.astype(np.float32) / 2**31
        elif width == 4:
            data = np.frombuffer(raw, "<i4").astype(np.float32) / 2**31
        else:
            raise ValueError(f"{path}: unsupported sample width {width}")
    except wave.Error:  # float or other non-PCM formats
        from scipy.io import wavfile
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Audacity's LIST chunks warn harmlessly
            rate, data = wavfile.read(path)
        channels = 1 if data.ndim == 1 else data.shape[1]
        if data.dtype.kind == "f":
            data = data.astype(np.float32)
        elif data.dtype == np.uint8:
            data = (data.astype(np.float32) - 128) / 128
        else:
            data = data.astype(np.float32) / float(np.iinfo(data.dtype).max + 1)
    data = data.reshape(-1, channels).mean(axis=1) if channels > 1 else data.reshape(-1)
    return np.clip(data, -1.0, 1.0).astype(np.float32), int(rate)


def envelope_db(x, rate, *, hop_ms: float = HOP_MS, win_ms: float = WIN_MS) -> tuple[np.ndarray, np.ndarray]:
    """RMS level in dBFS per window, with each window's centre time in seconds."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    hop = max(1, round(rate * hop_ms / 1000))
    win = max(1, round(rate * win_ms / 1000))
    if x.size < win:
        x = np.pad(x, (0, win - x.size))
    frames = np.lib.stride_tricks.sliding_window_view(x * x, win)[::hop]
    power = frames.mean(axis=1)
    level = np.maximum(10 * np.log10(np.maximum(power, 1e-30)), SILENT_DB)
    times = (np.arange(level.size) * hop + win / 2) / rate
    return times, level


def noise_floor_db(level: np.ndarray, percentile: float = FLOOR_PERCENTILE) -> float:
    return float(np.percentile(level, percentile))


def _threshold(level, threshold_db, rise_db) -> float:
    return float(threshold_db) if threshold_db is not None else noise_floor_db(level) + rise_db


def _crossing(times, level, i, thr) -> float:
    """Interpolated time the level crosses ``thr`` between frames i-1 and i."""
    a, b = level[i - 1], level[i]
    if b == a:
        return float(times[i])
    frac = min(1.0, max(0.0, (thr - a) / (b - a)))
    return float(times[i - 1] + frac * (times[i] - times[i - 1]))


def _edges(above: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    change = np.flatnonzero(np.diff(above.astype(np.int8))) + 1
    rising = change[above[change]]
    falling = change[~above[change]]
    return rising, falling


def onsets(x, rate, *, threshold_db: float | None = None, rise_db: float = 12.0, hop_ms: float = HOP_MS,
           min_gap_s: float = 0.25, win_ms: float = WIN_MS) -> list[float]:
    """Seconds where sound rises through the threshold after at least ``min_gap_s`` below it.

    Rises after a shorter dip belong to the sound already in progress (a
    syllable gap is not a new onset). A recording that starts above the
    threshold has no observed onset for that first sound. The quiet run before
    the first rise counts as long enough.
    """
    times, level = envelope_db(x, rate, hop_ms=hop_ms, win_ms=win_ms)
    thr = _threshold(level, threshold_db, rise_db)
    above = level >= thr
    rising, falling = _edges(above)
    out: list[float] = []
    for i in rising:
        before = falling[falling < i]
        if before.size and times[i] - times[before[-1]] < min_gap_s:
            continue
        out.append(_crossing(times, level, i, thr))
    return out


def offsets(x, rate, *, after_s: float = 0.0, threshold_db: float | None = None, hold_s: float = 0.15,
            hop_ms: float = HOP_MS, rise_db: float = 12.0, win_ms: float = WIN_MS) -> list[float]:
    """Seconds (at or after ``after_s``) where sound falls below the threshold and stays below for ``hold_s``.

    A fall whose quiet run is cut short by the end of the recording is not
    confirmed and is not returned: a sound still going at the end has no offset.
    """
    times, level = envelope_db(x, rate, hop_ms=hop_ms, win_ms=win_ms)
    thr = _threshold(level, threshold_db, rise_db)
    above = level >= thr
    rising, falling = _edges(above)
    end = times[-1] if times.size else 0.0
    out: list[float] = []
    for i in falling:
        t = _crossing(times, level, i, thr)
        if t < after_s:
            continue
        later = rising[rising > i]
        quiet = times[later[0]] - times[i] if later.size else end - times[i] + hop_ms / 1000
        if quiet >= hold_s - 1e-9:
            out.append(t)
    return out


def read_audacity_labels(path) -> list[tuple[float, float, str]]:
    """Audacity "Export Labels" text: ``start<TAB>end<TAB>label`` per line, seconds.

    Point labels have start == end. Spectral-selection lines (starting with a
    backslash) are skipped. A decimal comma from a localized export is accepted.
    """
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.startswith("\\"):
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            raise ValueError(f"{path}:{n}: expected start<TAB>end<TAB>label")
        try:
            start, end = (float(p.strip().replace(",", ".")) for p in parts[:2])
        except ValueError as exc:
            raise ValueError(f"{path}:{n}: bad time: {exc}") from exc
        if not (math.isfinite(start) and math.isfinite(end)) or end < start:
            raise ValueError(f"{path}:{n}: times must be finite with end >= start")
        out.append((start, end, parts[2].strip() if len(parts) > 2 else ""))
    return out


def split_label(text: str, kinds) -> tuple[str | None, str | None]:
    """``"interrupt_onset T07"`` / ``"T07:interrupt_onset"`` -> (kind, trial). Either may be absent."""
    tokens = [t for t in re.split(r"[\s:;,]+", text.strip()) if t]
    kind = next((t for t in tokens if t in kinds), None)
    trial = next((t for t in tokens if t not in kinds), None)
    return kind, trial
