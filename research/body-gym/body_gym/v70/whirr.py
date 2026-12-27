"""The sound of Loopy's own motors in the gym, made from how its body really moves.

Whoever dances hears it. Without this a song that is cut leaves silence behind in the gym, and on the robot it leaves the whirr
of the dance, which the ears took for the song for 24 s on 25 December 2026.

These synthetic spectra are deliberately coarse. No recordings or fitted per-band profiles are needed.
"""

from __future__ import annotations

import numpy as np

from loopy.sound.hearing import HANN, HOP, MEL, TICK, WIN
from loopy.sound.motors import RISES, speeds

from .contract import HZ

# dBFS in each band at 100 degrees or millimetres a second. The six legs of the head hum at 400 Hz and rattle up to 2 kHz, the ears hiss from 3 kHz on.
HEAD = np.interp(np.arange(MEL.shape[1]), [0, 4, 9, 13, 21, 31], [-80, -44, -50, -48, -66, -65])
EAR = np.interp(np.arange(MEL.shape[1]), [0, 15, 20, 24, 31], [-75, -78, -70, -60, -63])
UNEVEN, KEEPS = 7.0, 0.84  # dB by which it comes and goes, and how much of that is still there a tick later
LEAST = 6.0  # a second: slower than this they are silent
GAIN = -8.0, 2.0  # dB that the microphone makes of it from one scene to the next, less after a loud song
BINS = np.arange(WIN // 2 + 1)
SPREAD = WIN * HOP / np.square(HANN).sum() ** 2  # of the noise below, so that a band comes out as loud as it is asked for


def _bins(bands):
    """The power of every bin for these levels of the bands."""
    here = (BINS @ MEL) / MEL.sum(0)  # the middle of each band
    return 10 ** (np.interp(BINS, here, bands - 10 * np.log10(MEL.sum(0))) / 10)


class Whirr:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng((seed, 77))
        self.gain, self.uneven, self.was = self.rng.uniform(*GAIN), self.rng.normal(0, UNEVEN, 3), None
        self.head, self.ear, self.tail = _bins(HEAD), _bins(EAR), np.zeros(WIN + HOP)

    def __call__(self, pose) -> np.ndarray:
        """The next 20 ms, now that the body has come to this pose, as samples of a 16 bit microphone at 16 kHz."""
        speed = np.zeros(3) if self.was is None else np.array(speeds(self.was, pose, 1 / HZ))
        self.was = np.array(pose, float)
        self.uneven = KEEPS * self.uneven + np.sqrt(1 - KEEPS**2) * self.rng.normal(0, UNEVEN, 3)
        mean = np.log(10) / 20 * UNEVEN**2  # what is uneven is louder on average than its middle
        head, right, left = 10 ** ((self.gain + self.uneven - mean) / 10) * np.where(speed > LEAST, (speed / 100) ** RISES, 0)
        size = np.sqrt((head * self.head + (right + left) * self.ear) * SPREAD)
        for k in range(TICK // HOP):
            self.tail[k * HOP : k * HOP + WIN] += np.fft.irfft(size * np.exp(2j * np.pi * self.rng.random(len(size))), WIN) * HANN
        out, self.tail = self.tail[:TICK], np.concatenate([self.tail[TICK:], np.zeros(TICK)])
        return out


def heard(poses, seed=0) -> np.ndarray:
    """The sound of a whole movement, one measured pose a tick."""
    whirr = Whirr(seed)
    return np.concatenate([whirr(p) for p in poses])
