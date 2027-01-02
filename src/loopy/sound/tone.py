"""The color of her voice: a few gentle hills and valleys in its spectrum, and nothing else.

    tone = Tone(((2600, .9, -4), (250, .7, 3)))      (Hz, how narrow, dB)
    tone(x)                                          float32 at 24 kHz in any pieces, as many back and none of them later

A designed voice may have an edge that its description doesn't take away, and another voice would lose more than that. Turned down here it stays the same voice.
Which hills and valleys suit one is for somebody's ears to say.
"""

from __future__ import annotations

import math

import numpy as np

RATE = 24000
TAPS = 512  # 21 ms. By then what a hill as low and as narrow as is allowed still rings with is under a thousandth
LOW_HZ, HIGH_HZ, NARROW, MOST_DB, MOST = 150., 9000., (.4, 2.), 9., 4


def checked(hills):
    """The same as numbers, or ValueError: no file makes her squeal."""
    hills = tuple(tuple(map(float, hill)) for hill in hills)
    if len(hills) > MOST or any(len(h) != 3 or not all(map(math.isfinite, h)) or not LOW_HZ <= h[0] <= HIGH_HZ or not NARROW[0] <= h[1] <= NARROW[1] or abs(h[2]) > MOST_DB for h in hills):
        raise ValueError("a tone is at most four times (Hz, how narrow, dB)")
    return hills


def _rings(hills):
    """What comes out for a single click."""
    out = np.zeros(TAPS)
    out[0] = 1.
    for hz, narrow, db in hills:
        a, w = 10 ** (db / 40), 2 * math.pi * hz / RATE
        wide = math.sin(w) / (2 * narrow)
        b, c = (1 + wide * a, -2 * math.cos(w), 1 - wide * a), (1 + wide / a, -2 * math.cos(w), 1 - wide / a)
        x1 = x2 = y1 = y2 = 0.
        for i, x in enumerate(out.tolist()):
            y = (b[0] * x + b[1] * x1 + b[2] * x2 - c[1] * y1 - c[2] * y2) / c[0]
            out[i], x1, x2, y1, y2 = y, x, x1, y, y1
    return out.astype(np.float32)


class Tone:
    def __init__(self, hills=()):
        self.rings = _rings(checked(hills)) if hills else None
        self.before = np.zeros(TAPS - 1, np.float32)

    def __call__(self, x):
        if self.rings is None or not len(x):
            return x
        x = np.concatenate((self.before, x))
        self.before = x[-(TAPS - 1):]
        return np.convolve(x, self.rings, "valid").astype(np.float32)
