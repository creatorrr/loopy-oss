"""Short-lived conversational cues for the local body, independent of motor authority."""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass

import numpy as np

# Only a direction to the actor. The lines themselves can have opposite
# meanings under different readings, and reporting a feeling isn't an order.
_READING = re.compile(
    r"^(?:hey |now |this time |loopy |please |(?:can|could|would) you )*"
    r"(?:act|sound|(?:perform|deliver|read|say)(?: (?:it|that|this|the same|the|those|these|line|words|again)){0,5}"
    r" (?:with|in a|like|as if you're))"
    r"(?: (?:really|very|so|pure|more|deeply|absolutely|full of)){0,3} "
    r"(?:(?P<bright>joy|joyful(?:ly)?|delighted|happy|happily|excited(?:ly)?|excitement|elated|delight)"
    r"|(?P<disappointed>sad(?:ly|ness)?|disappointed|disappointment|heartbroken|heartbreak|devastated)"
    r"|(?P<wonder>surprised|surprise|amazed|awe|wonder|curious(?:ly)?)"
    r"|(?P<neutral>neutral(?:ly)?|calm(?:ly)?|matter[ -]of[ -]fact|deadpan))\b"
)


def requested_reading(text):
    words = " ".join(re.sub(r"[,!?:.]", " ", text[:256].casefold().replace("’", "'")).split())
    match = _READING.match(words)
    return match.lastgroup if match else None


@dataclass(frozen=True)
class Cue:
    role: str
    act: str
    affect: str | None

    def describe(self):
        return f"{self.role} — {self.act}"


def cue_for(kind: str, text: str) -> Cue:
    """Project the conversation onto a fixed vocabulary. Never copy directives into a prompt."""
    role = "Person" if kind == "user_text" else "Loopy"
    words = " ".join(text[-512:].casefold().replace("’", "'").split())
    if re.search(r"\b(sorry|hurts?|worried|scared|sad|bad news|terrible|upset|hard day|struggling)\b", words):
        return Cue(role, "serious moment", "concerned")
    if re.search(r"\b(not sure|i don't know|uncertain|maybe|i wonder)\b", words):
        return Cue(role, "uncertainty", "curious")
    if re.search(r"\b(remember|remind|recall|did i (?:call|say|tell))\b", words):
        return Cue(role, "shared memory", "curious")
    if re.search(r"\b(jokes?|funny|pun|make me laugh|hilarious|kidding|teasing|riddle)\b", words):
        return Cue(role, "playful exchange", "joyful")
    if re.search(r"\b(hooray|yay|amazing|great news|i won|we did it|fantastic|congratulations|excited)\b", words):
        return Cue(role, "celebration", "joyful")
    if re.search(r"\b(hello|hi|hey loopy|good (?:morning|evening)|welcome back)\b", words):
        return Cue(role, "greeting", "curious")
    if "?" in words or re.match(r"^(what|where|why|which|how|who|when|can you see)\b", words):
        return Cue(role, "question", "curious")
    return Cue(role, "conversation", None)


class Dialogue:
    """Keep only the current exchange and the speaker's actual playout envelope."""

    def __init__(self):
        self.exchange = {}
        self.levels = deque(maxlen=128)
        self.last_user = None
        self.reading = self.reading_turn = None

    def observe(self, kind, utterance, at, text):
        if kind == "user_text":
            if utterance != self.last_user:
                self.last_user = utterance
                self.exchange.clear()
                self.reading_turn = None
            self.reading = requested_reading(text)
        self.exchange[kind] = (cue_for(kind, text), at)

    def reading_for(self, turn, now):
        """Bind a fresh direction to one reply, across clause boundaries."""
        if self.reading and turn:
            if self.reading_turn is None and 0 <= now - self.exchange["user_text"][1] <= 6.:
                self.reading_turn = turn
            if self.reading_turn == turn:
                return self.reading
        return None

    def current(self, now):
        return [cue for cue, stamp in self.exchange.values() if 0 <= now - stamp <= 6.]

    def offer(self, samples, audible_at):
        # Mono 20 ms blocks scheduled by the SDK playback path. The speaker
        # often has several hundred milliseconds queued when a caption arrives.
        rms = float(np.sqrt(np.mean(samples * samples)))
        if rms > .012:
            self.levels.append((audible_at, min(1., (rms - .012) * 7.5)))

    def emphasis(self, now):
        # Anticipate the speaker by 80 ms to cover the writer's acceleration.
        while self.levels and self.levels[0][0] < now - .14:
            self.levels.popleft()
        return max((level for stamp, level in self.levels if stamp <= now + .08), default=0.)
