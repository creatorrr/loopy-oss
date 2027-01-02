"""Small, context-free parts of a conversation in Kore's own voice, and the count that she says out loud.

The recordings are an optional local collection (``assets/sound/kore``), omitted here. ``tools/dev/body_sounds.py replies``
makes them. Without them her voice turns a question down itself, nobody says "wait" while she looks in her book, and a
giggle that the voice forgets stays away.
"""

import logging
import re
from functools import cache

import numpy as np
import soundfile as sf

from loopy.contracts.performance import COUNT_WORDS
from loopy.paths import CHECKOUT_ROOT

LOG = logging.getLogger("loopy.voice")
FOLDER = CHECKOUT_ROOT / "assets/sound/kore"
WORDS = {
    "ask": "You'd have to ask them.",
    "theirs": "That's for them to say.",
    "own": "I let people tell their own stories.",
    "roll": "I don't do roll call.",
    "ask2": "Best to ask them yourself.",
    "privacy": "I keep other people's business to myself.",
    "hmm": "Hm. Let me think.",
    "wait": "Mm, wait.",
    "second": "Hang on a second.",
    "giggle": "(Giggles)",
}
REPLIES = "ask", "theirs", "own", "roll", "ask2", "privacy"  # to a question about what somebody else has said or done
PAUSES = "wait", "hmm", "second"  # while she looks in her book


def _clip(key):
    samples, rate = sf.read(FOLDER / f"{key}.flac", dtype="int16")
    if rate != 24000 or samples.ndim != 1 or not 0 < len(samples) <= 72000:
        raise ValueError(f"{key}.flac has to have one channel at 24 kHz and last three seconds at most")
    return samples.astype("<i2", copy=False).tobytes()


@cache
def lines():
    """{key: (words, sound)} of every clip that is there. Read once off the host loop. Keep the live path at 24 kHz, before its usual level control.

    The six replies only count together. Otherwise it would depend on the turn whether a question is turned down by a recording.
    """
    sounds, missing = {}, []
    for key, text in WORDS.items():
        try:
            sounds[key] = text, _clip(key)
        except (OSError, RuntimeError, ValueError) as why:  # no such file, or half of one
            missing.append(f"{key}.flac" + f" ({why})" * (FOLDER / f"{key}.flac").is_file())
    if not all(key in sounds for key in REPLIES):
        for key in REPLIES:
            sounds.pop(key, None)
    if missing:
        LOG.warning("Kore's short replies are not supplied, and this is missing from %s: %s. Her voice does without them. assets/sound/README.md says what for and how to make them",
                    FOLDER, ", ".join(missing))
    return sounds


class SpokenCounts:
    """Mark a separated count at the first voiced packet of each number.

    Kore can deliver "three" in the transcript while the queued PCM is
    still on "one". Count only distinct sounds in the admitted 24 kHz
    stream. Let the normal playback clock turn offsets into wall time.
    This never supplies a number the model didn't say, or starts a move.
    """

    def __init__(self, mark):
        self.mark = mark
        self.reset()

    def reset(self, turn=None):
        self.turn = turn
        self.text = self.sent = ""
        self.ends = []
        self.heard = 0
        self.gap = self.elapsed = 24000
        self.ordinary = False

    def __call__(self, turn, text):
        if self.turn != turn:
            self.reset(turn)
        self.text = text
        if not self.ordinary:
            words = list(re.finditer(r"\w+\W*", text))
            self.ordinary = not words or any(
                COUNT_WORDS.get(w, w) not in COUNT_WORDS.values() for w in re.findall(r"\w+", text.casefold())
            )
            self.ends = [w.end() for w in words]
        self._advance()

    def packet(self, turn, data):
        if self.turn != turn:
            self.reset(turn)
        if self.ordinary or not data:
            return
        pcm = np.frombuffer(data, dtype="<i2")
        # Six quiet 20 ms frames separate numbers. A consonant inside
        # one number is not a second onset.
        if pcm.max() >= 400 or pcm.min() <= -400:
            if self.gap >= 2880 and self.elapsed >= 6720:
                self.heard += 1
                self.elapsed = 0
                self._advance()
            self.gap = 0
        else:
            self.gap += len(pcm)
        self.elapsed += len(pcm)

    def _advance(self):
        if self.ordinary:
            prefix = self.text
        elif self.ends and self.heard:
            prefix = self.text[: self.ends[min(len(self.ends), self.heard) - 1]]
        else:
            return
        if prefix != self.sent:
            self.mark(self.turn, prefix)
            self.sent = prefix
