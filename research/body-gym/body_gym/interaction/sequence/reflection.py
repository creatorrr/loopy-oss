"""Stress-test the short interruption window. No access to microphones or devices."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.signal import correlate


def copied(pair):
    """Fit one delayed, scaled copy to the three active interruption frames.

    Both alignment and leftover energy must support the hypothesis. Treat an
    active residual (possible double talk) as new speech. This detects digital
    copies in a simulation and is not an acoustic echo canceller.
    """
    n = 3 * 320
    if len(pair) < n:
        return False
    x = pair[-(n + 9600) :, 1].astype(float)
    y = pair[-n:, 0].astype(float)
    energy = np.dot(y, y)
    if energy < 1e-6 or not np.isfinite(pair[-n:]).all():
        return False
    dot = correlate(x, y, mode="valid", method="fft")
    integral = np.r_[0, np.cumsum(x * x)]
    powers = np.maximum(1.0e-8, integral[n:] - integral[:-n])
    match = dot**2 / powers
    i = int(match.argmax())
    if match[i] < 0.92**2 * energy:
        return False
    residual = y - x[i : i + n] * (dot[i] / powers[i])
    return bool(np.mean(residual.reshape(3, 320) ** 2, axis=1).max() < 0.006**2)


def voiced(x):
    return (np.mean(x[-960:].reshape(3, 320) ** 2, axis=1) > 0.006**2).all()


def diagnostic(root):
    from ..panel import audio
    from .conversation import schedule
    from .perform import echo

    rng = np.random.default_rng(10103)
    speech = np.concatenate(
        [x for r, x, t, end in schedule(root, True) if r["goal"] != "room"]
    )
    others = [
        audio(dict(id=str(j), path=root / "other" / f"voice-{j}.wav")) for j in range(4)
    ]
    counters = {}
    for j, wave in enumerate(others):
        clips = [
            wave[i - 960 : i]
            for i in range(960, len(wave), 640)
            if voiced(wave[i - 960 : i])
        ]
        if not clips:
            raise ValueError("Voice has no eligible windows")

        def score(name, room, own, index=j):
            if not voiced(room):
                return
            stats = counters.setdefault(name + "-" + str(index), Counter())
            pair = np.column_stack((room, own))
            stats.update(total=1, original=int(echo(pair)), short=int(copied(pair)))

        for i in range(12800, len(speech), 3840):
            out = speech[i - 12800 : i]
            talk = clips[int(rng.integers(len(clips)))]
            add = np.pad(talk, (len(out) - 960, 0))
            score("talk", add, out)
            for lag in (0, 960, 4160):
                segment = speech[i - lag - 960 : i - lag]
                for scale in (0.18, 0.64):
                    y = np.pad(segment * scale, (len(out) - 960, 0))
                    if voiced(y):
                        score("echo", y, out)
                        score("noise", y + rng.normal(0, 0.001, len(y)), out)
                        score("both", y + add, out)
    return counters


if __name__ == "__main__":
    root = Path(sys.argv[1])
    data = diagnostic(root)
    (root / "copies.json").write_text(json.dumps(data, indent=2))
    for name in ("talk", "echo", "noise", "both"):
        print(name, sum((v for k, v in data.items() if k.startswith(name)), Counter()))
