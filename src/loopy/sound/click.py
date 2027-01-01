"""The sound with which Loopy takes a picture for her album: a small toy camera that snaps and winds on, and no telephone's.

    click()     a ``Click``: the samples at 24 kHz, and how far into them the moment of the picture is

Nobody has recorded it. A shutter is told by its two halves, .06 s apart: one curtain opens and the other one closes, each a short rush of noise
with a little body that rings. Then a small wheel winds on, tooth by tooth.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import numpy as np

RATE = 24000
LOUD = .34  # its peak. Noise is softer than it peaks, and this is as loud as the latch was that clicked here before. She speaks with peaks of .9
SECONDS = .36


class Click(NamedTuple):
    samples: np.ndarray
    moment: float  # seconds until the first curtain, which is the picture


def shutter(seed=3):
    rng, out = np.random.default_rng(seed), np.zeros(round(SECONDS * RATE))

    def put(at, sound):
        first = round(at * RATE)
        out[first:first + len(sound)] += sound[:len(out) - first]

    def rushes(at, size, mid, wide, rise, fall, lasts=.12):
        """Noise about ``mid`` Hz, ``wide`` octaves to either side, that comes within ``rise`` seconds and is down to a third ``fall`` later."""
        t = np.arange(round(lasts * RATE)) / RATE
        spectrum, f = np.fft.rfft(rng.normal(0, 1, len(t))), np.fft.rfftfreq(len(t), 1 / RATE)
        noise = np.fft.irfft(spectrum * np.exp(-.5 * (np.log2(np.maximum(f, 1.) / mid) / wide) ** 2), len(t))
        put(at, size * noise / np.abs(noise).max() * np.minimum(1, t / rise) * np.exp(-np.maximum(0, t - rise) / fall))

    def rings(at, size, *tones):
        """(Hz, how strong, seconds until a third of it is left) of what is struck."""
        t = np.arange(round(.15 * RATE)) / RATE
        put(at, size * sum(strong * np.sin(2 * np.pi * hz * t) * np.exp(-t / lasts) for hz, strong, lasts in tones) * np.minimum(1, t / .0005))

    rings(0., .42, (520, 1, .009), (980, .6, .006))
    rushes(0., 1.05, 3800, 1., .0004, .0055)
    rushes(.06, .98, 3000, 1.1, .0004, .006)
    rings(.06, .55, (400, 1, .012), (860, .4, .007))
    for tooth in range(7):  # the wheel, which begins and ends softly
        at = .125 + (tooth + rng.uniform(-.12, .12)) / 46
        rushes(at, .33 * (.7 + .3 * rng.random()) * np.sin(np.pi * (tooth + .5) / 7.59) ** .5, 2700, .5, .0003, .0016, .02)
    out[-240:] *= np.linspace(1, 0, 240)
    return (out * LOUD / np.abs(out).max()).astype(np.float32)


@functools.cache
def click():
    return Click(shutter(), 0.)
