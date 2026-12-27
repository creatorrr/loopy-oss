"""A movement that waits for a sound that Loopy itself is about to make.

System 2 asks for a movement before its voice is heard, by two to four seconds in Play. A laugh of the body was
over when the laughter began. So it may name the sound that a movement belongs to, and the body begins with that.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from loopy.contracts.performance import _tokens, whole_words

SOUND_WAIT_S = 5.   # then the movement comes without it. In Play the sound was heard 2.5 and 3.8 s after the request
AHEAD_S = 2.        # and so much later if the sound is known by then to be on its way. Words are known about a second before they are heard
LAST_WORD_S = .5    # nothing follows a word for this long, so it is whole
UNWRITTEN_S = .4    # a voice without a word in its transcript for this long makes a sound that nobody writes down. A breath is shorter
VOICE = "voice"     # whatever Loopy says next

# What a request may call a sound without words, and how it is written when it is not in brackets.
# "[laugh]" and "ha ha" are laughter. "Then I had to laugh" is not.
NEVER = r"(?!)"
NOISES = (
    (r"laugh\w*|chuckl\w*|giggl\w*|snicker\w*|cackl\w*", r"\b(?:mwa|mua|bwa|ba)?ha(?:[\s,.!-]*ha)+a*h?\b|\bhe(?:[\s,.!-]*he)+h?\b|\bheh\b|\bha!"),
    (r"sigh\w*|exhal\w*", r"\bphew\b|\bh*a+h{2,}\b|\bh+aa+h*\b|\bh{3,}\b"),
    (r"cry\w*|cries|sob\w*|sniff\w*|whimper\w*|weep\w*", r"\bboo[\s-]?hoo\b|\bwa+h+\b"),
    (r"gasp\w*|inhal\w*", NEVER),
    (r"yawn\w*", r"\bh*a+h{2,}\b|\bh+aaa+h*\b"),
    (r"sneez\w*", r"\bh*a+h*\W*t?choo+\b|\bh*atchoo+\b"),
    (r"cough\w*|throat", r"\bahem\b"),
    (r"hum|hums|humming", r"\bh+m{2,}\b|\bla(?:[\s,-]*la)+\b"),
    (r"groan\w*|grumbl\w*|growl\w*", r"\bu+gh+\b|\bgr{2,}\w*\b"),
    (r"whistl\w*", NEVER),
    (r"ta[\s-]?da+h?", r"\bta+[\s-]?da+h*\b"),  # which is sung more than said
)


def noise(name):
    """The pattern of a sound without words, or None when ``name`` is something to say."""
    for called, written in NOISES:
        if re.search(rf"\b(?:{called})\b", name, re.I) or re.search(written, name, re.I):
            return re.compile(rf"[\[(*][^\])*]*\b(?:{called})|{written}", re.I)


def valid_sound(name):
    return isinstance(name, str) and len(name) <= 40 and name.isprintable() and 1 <= len(_tokens(name)) <= 6


class OwnSound:
    """Whether Loopy has begun to make this sound since it was asked for. ``marked`` is the MarkedPlayback of its voice."""

    def __init__(self, name, marked, now):
        self.name, self.marked, self.noise, self.phrase = name, marked, noise(name), _tokens(name)
        self.since, self.last = now, self._sounded(now)
        self.turn, self.skip = self.last[0], len(self.last[1])  # what was heard before the request is not the answer to it
        self.already, self.known = self._on(now), self._newest()

    def _newest(self):
        turn = next(reversed(self.marked.turns), None)
        return turn, self.marked.whole(turn)

    def _in(self, text, known=None):
        """Whether it is in what has been said since the request. ``known`` as in ``whole_words``."""
        if self.noise is not None:
            return self.noise.search(text) is not None
        words, size = whole_words(text, known), len(self.phrase)
        return any(words[k:k + size] == self.phrase for k in range(len(words) - size + 1))

    def coming(self):
        """It has been written since the request, and will be heard in a moment."""
        (old, before), (turn, text) = self.known, self._newest()
        return turn != old and bool(text) if self.phrase == [VOICE] else self._in(text[len(before) if turn == old else 0:])

    def _on(self, now):
        """The voice was quicker than the request: this very sound is what is heard now, or it has only just ended."""
        text = self.last[1]
        if self.turn is None and self.marked.observation(now).get("playback_words_tail"):
            text = self.marked.whole(next(key for stamp, _, key, _ in reversed(self.marked.chunks) if stamp <= now))
        if self.noise is None:
            return self.phrase != [VOICE] and _tokens(text)[-len(self.phrase):] == self.phrase
        made = list(self.noise.finditer(text))
        return bool(made) and not _tokens(text[made[-1].end():])

    def _sounded(self, now):
        playing = self.marked.observation(now)
        return playing.get("playback_turn"), playing.get("playback_prior_words", "") + playing.get("playback_words", "")

    def begun(self, now):
        if self.already or self.noise is not None and self.marked.unwritten(now) >= UNWRITTEN_S:
            return True
        heard = self._sounded(now)
        if heard[0] is not None and heard != self.last:
            self.last, self.since = heard, now
        turn, text = self.last
        if turn is None:
            return False
        if self.phrase == [VOICE]:
            return turn != self.turn
        start = self.skip if turn == self.turn else 0
        return self._in(text[start:], None if now - self.since >= LAST_WORD_S else self.marked.whole(turn)[start:])


@dataclass
class WaitingMove:
    """A movement that was asked for and accepted. Every stop, interruption and newer request takes it away."""
    effect: object
    sound: OwnSound
    start: Callable[[], None]
    until: float
    called: bool = False

    def due(self, now):
        return self.sound.begun(now) or now >= self.until + AHEAD_S * self.sound.coming()
