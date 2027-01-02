"""A voice of her own is as loud in every session as the voice it took the place of, and its loud moments are turned down and not bent.

    level = Level(5., hills)    ``gain_db`` of the voice, what it probably needs, and its ``sound.tone``
    level(samples)              int16 at 24 kHz in any pieces, as many bytes back. Everything comes out ``AHEAD_S`` later

GPT-Live makes the same voice up to 5 dB louder or softer from one session to the next. A fixed gain that fits the soft ones pressed 28 % of her loud
ones against the ceiling, and what is pressed flat buzzes and is hard to follow. So how loud she speaks is measured while she does,
slowly, so that a whisper stays one, and before a loud moment the gain goes down as a whole, in time, and comes back after it.
"""

from __future__ import annotations

import math

import numpy as np

from loopy.sound.tone import Tone

RATE = 24000
LIKE_DB = -15.  # how loud speech is, over the pieces in which there is some. The first voice had -14.8 to -15.9 in three sessions
USUAL_DB = 8.  # what every voice gets, see ``gpt_media.playback_pcm``
STRAYS_DB = -12., 6.  # and how far down and up one session may be from what its voice probably needs. Too loud is worse than too soft
CEILING = .85
STEP = 12  # samples, half a millisecond
AHEAD = 10  # steps
PIECE = 480  # samples that are measured together
AHEAD_S = AHEAD * STEP / RATE
BACK_S = .06  # in which the gain is two thirds of the way back
KNOWS_S, SLOW_S = .6, 5.  # of speech until it says something, and that count
MOST_DB_S = -5., 1.5  # how fast the gain follows, down and up, in a second of speech
QUIET = 10 ** (-42 / 20)  # as it comes in, softer than this is a pause or a breath


class Level:
    def __init__(self, gain_db=0., tone=()):
        self.tone = Tone(tone)  # how loud she is gets measured before it, so that it changes nothing but the color
        self.usual = self.gain_db = self.last_db = USUAL_DB + gain_db
        self.power, self.heard = 0., 0.  # of her speech as it comes in, and seconds of it
        self.piece, self.sum = 0, 0.  # samples of the piece that is being measured, and their power
        self.rest = np.zeros(0, np.float32)  # not yet a whole step
        self.wait = np.zeros(AHEAD * STEP, np.float32)  # what is still to come out
        self.needs = np.ones(AHEAD, np.float32)  # and how far each step of that has to come down
        self.down, self.out = 1., np.zeros(STEP, np.float32)

    def _measured(self):
        """A piece is over. What it says counts from the next one on."""
        loud, self.piece, self.sum, self.last_db = self.sum / PIECE, 0, 0., self.gain_db
        if loud < QUIET * QUIET:
            return
        s = PIECE / RATE
        self.heard += s
        self.power += (loud - self.power) * min(1., s / min(self.heard, SLOW_S))
        if self.heard >= KNOWS_S:
            wanted = min(max(LIKE_DB - 10 * math.log10(self.power), self.usual + STRAYS_DB[0]), self.usual + STRAYS_DB[1])
            self.gain_db += min(max(wanted - self.gain_db, MOST_DB_S[0] * s), MOST_DB_S[1] * s)

    def _louder(self, x):
        parts = []
        while len(x):
            part, x = x[:PIECE - self.piece], x[PIECE - self.piece:]
            way = (self.piece + np.arange(1, len(part) + 1, dtype=np.float32)) / PIECE  # from the gain before to this one, over the piece
            parts.append(part * 10 ** ((self.last_db + (self.gain_db - self.last_db) * way) / 20))
            self.piece, self.sum = self.piece + len(part), self.sum + float(np.dot(part, part))
            if self.piece == PIECE:
                self._measured()
        return parts

    def __call__(self, samples):
        x = np.asarray(samples).reshape(-1).astype(np.float32) / 32768
        n, x = len(x), np.concatenate((self.rest, *map(self.tone, self._louder(x))))
        whole = len(x) // STEP
        self.rest = x[whole * STEP:]
        if whole:
            x = x[:whole * STEP]
            ahead = np.concatenate((self.needs, np.minimum(1., CEILING / np.maximum(np.abs(x).reshape(whole, STEP).max(1), 1e-6))))
            self.needs, x = ahead[whole:], np.concatenate((self.wait, x))
            self.wait, x = x[whole * STEP:], x[:whole * STEP]
            gains, back = np.empty(whole + 1, np.float32), 1 - math.exp(-STEP / RATE / BACK_S)
            gains[0] = self.down
            for i in range(whole):  # as low as the lowest that comes, reached in even steps by the time it is there
                g, coming = self.down, ahead[i:i + AHEAD + 1]
                g += (1. - g) * back
                for j, need in enumerate(coming):
                    if need < g:
                        g = min(g, max(need, self.down + (need - self.down) / max(1, j)))
                self.down = gains[i + 1] = g
            curve = (gains[:-1, None] + (gains[1:] - gains[:-1])[:, None] * (np.arange(1, STEP + 1, dtype=np.float32) / STEP)).reshape(-1)
            self.out = np.concatenate((self.out, np.clip(x * curve, -.95, .95)))
        y, self.out = self.out[:n], self.out[n:]
        return np.rint(y * 32768).astype("<i2").tobytes()
