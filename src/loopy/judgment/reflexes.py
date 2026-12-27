"""The start at a sudden sound and the turn of the ears at its own name, before anybody has judged anything."""

from __future__ import annotations

import math
from collections import deque

from loopy.judgment.facts import named
from loopy.sound.hearing import COL


class Reflexes:
    """Answers a sudden sound before anybody knows what it was, and its own name as soon as it is heard.

    A rise as steep and loud as this one, before the ear hears speech in it, is almost never a word. In 500 dev
    scenes three words did it, and two bangs in five. The other bangs are caught when the perception reports a
    sound, 0.1 s later. The features have Loopy's own voice taken out.
    """

    ONSET, JUMP, LEVEL, SPEECH = 0.8, 1.2, 1.75, 0.35
    APART_S = 0.7  # one sound gets one reflex
    FRESH_S = 0.4  # and only soon after it could be heard
    SIZE = {"very loud": 1.0, "loud": 0.8, "ordinary": 0.5}

    def __init__(self, late_s=0.0):
        """``late_s`` is how old a sound already is when it is heard."""
        self.late_s = late_s
        self.rise, self.last, self.known, self.names = deque(maxlen=4), -math.inf, -math.inf, 0

    def __call__(self, now, hear, scene):
        """(kind, bearing, size) or None."""
        found = self._sudden(hear) or self._sound(now, scene) or self._name(scene)
        if found is None or now - self.last < self.APART_S:
            return None
        self.last = now
        return found

    def _sudden(self, hear):
        if hear is None:
            return None
        self.rise.append(hear[COL["onset"]])
        if max(self.rise) < self.ONSET or hear[COL["jump"]] < self.JUMP or hear[COL["outside"]] < self.LEVEL or hear[COL["speech"]] > self.SPEECH:
            return None
        return _surprise(int(hear[COL["repeats"]]), None, 1.0)

    def _sound(self, now, scene):
        """The newest sound the perception has only just reported."""
        fresh = [h for h in scene.sounds if h.ago < self.FRESH_S + self.late_s and now - h.ago > self.known + 0.05] if scene else []
        if not fresh:
            return None
        h = min(fresh, key=lambda h: h.ago)
        self.known = now - h.ago
        if h.loud not in self.SIZE:
            return None
        if h.what == "a sudden loud noise":
            return _surprise(h.like_before, h.bearing, self.SIZE[h.loud])
        return ("catch", h.bearing, size) if (size := self.SIZE[h.loud] / (1 + 0.8 * h.like_before)) > 0.2 else None

    def _name(self, scene):
        if not scene:
            return None
        calls = [v for v in scene.voices for _ in range(named(v.words))]
        before, self.names = self.names, len(calls)
        return ("catch", calls[-1].bearing, 0.7) if self.names > before else None


def _surprise(repeats, bearing, size):
    return ("start", bearing, size) if not repeats else ("catch", bearing, size / (1 + 0.8 * repeats))
