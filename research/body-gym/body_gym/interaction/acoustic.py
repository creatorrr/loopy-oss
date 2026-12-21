"""Causal 100 ms features for two synchronized 16 kHz streams, room first."""

import numpy as np

STEP = 1600
HISTORY = 80
HORIZONS = (0.25, 0.5, 1.0, 2.0)
TASKS = ("room", "playback", "overlap", "continues", "brief_reply", "floor_switch")
BANDS = (1, 3, 5, 8, 12, 18, 26, 38, 53, 74, 102, 133, 161)


def features(pcm):
    """Each block is independent. Never normalize against a whole recording."""
    x = np.asarray(pcm, dtype=np.float32).reshape(-1, 5, 320, 2)
    window = np.hanning(320).astype(np.float32)
    p = np.abs(np.fft.rfft(x * window[None, None, :, None], axis=2)) ** 2
    spec = np.add.reduceat(p, BANDS[:-1], axis=2)
    energy = np.sqrt((x * x).mean(axis=2) + 1e-12)
    slope = energy[:, -1] / (energy.mean(1) + 1e-5)
    return np.concatenate(
        (
            (np.log(spec.mean(1) + 1e-6) / 5).reshape(len(x), -1),
            np.log(energy.mean(1) + 1e-6) / 4,
            slope,
            (energy > 0.006).mean(1),
        ),
        axis=1,
    ).astype(np.float32)


def targets(vad):
    """Predict each future state using independent per-channel 20 ms VAD labels.

    Brief reply is a timing proxy, not a semantic judgment. Floor switch
    tracks paired activity changes rather than a human's visual attention.
    """
    from scipy.ndimage import maximum_filter1d

    n = len(vad) // 5
    sm = maximum_filter1d(vad.astype(np.int8), size=5, axis=0)
    begin = np.flatnonzero(np.diff(sm[:, 0], prepend=0) == 1)
    end = np.flatnonzero(np.diff(sm[:, 0], append=0) == -1) + 1
    short = np.zeros(len(vad), dtype=bool)
    for i, j in zip(begin, end, strict=True):
        if (
            5 <= j - i <= 50
            and vad[max(0, i - 25) : i, 1].any()
            and vad[j : j + 35, 1].any()
        ):
            short[i] = True
    counts = np.vstack((np.zeros((1, 2)), vad.cumsum(0)))
    starts = np.r_[0, short.cumsum()]
    edges = np.arange(1, n + 1) * 5
    current = (counts[edges] - counts[edges - 5]) >= 3
    results = []
    for horizon in HORIZONS:
        mid = edges + round(horizon * 50)
        hi = np.minimum(mid + 2, len(vad))
        lo = np.minimum(mid - 3, len(vad))
        future = (counts[hi] - counts[lo]) >= 3
        results.append(
            np.column_stack(
                (
                    future,
                    future.all(1),
                    current[:, 0] & future[:, 0],
                    starts[hi] > starts[edges],
                    current[:, 0] & ~future[:, 0] & future[:, 1],
                )
            )
        )
    return np.stack(results, axis=1).astype(np.float32)
