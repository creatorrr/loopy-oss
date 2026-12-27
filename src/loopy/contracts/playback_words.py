"""Align provider word updates with the audio bridge's estimated playback clock."""

import math
import re
from collections import OrderedDict, deque
from dataclasses import dataclass, field


@dataclass
class _Turn:
    received: int = 0
    scheduled: int = 0
    words: deque = field(default_factory=lambda: deque(maxlen=128))
    expressed: bool = False
    last_phrase: int = -1
    last_gesture: str = ""
    first_update: int | None = None


@dataclass(frozen=True)
class _Words:
    audible_at: int
    text: str
    start: int
    since: int
    end: int | None = None


def timing_features(previous, text, received_seconds, first_seconds):
    """Features available when Gemini delivers a cumulative transcription."""
    new = text[len(previous) :]
    previous_words = re.findall(r"\b[\w’']+\b", previous)
    new_words = re.findall(r"\b[\w’']+\b", new)
    return [
        received_seconds,
        first_seconds,
        max(0, received_seconds - first_seconds),
        len(previous_words),
        len(new_words),
        sum(map(len, previous_words)),
        sum(map(len, new_words)),
        len(re.findall(r"[.!?;]", previous)),
        previous.count(","),
        int(not previous),
    ]


def word_updates(previous, text, seconds, first):
    """Expand a provider delta into the word prefixes used by a fitted word clock."""
    base = timing_features(previous, text, seconds, first)
    start = len(previous) if text.startswith(previous) else 0
    spans = list(re.finditer(r"\S+\s*", text[start:]))
    consumed = 0
    for index, match in enumerate(spans, start=1):
        end = start + match.end()
        consumed += len(match.group().strip())
        yield (
            text[:end],
            [
                *base,
                index,
                consumed,
                index / len(spans),
                len(re.findall(r"[,;.!?]", text[start:end])),
            ],
        )
    if not spans:
        yield text, [*base, 0, 0, 1.0, 0]


_BOUNDARY = re.compile(
    r"""[.!?;]+["”'’]?\s+(?=\S)|,\s+(?=(?:but|yet|actually|on second thought)\b)""",
    re.I,
)
_ATTRIBUTION = re.compile(
    r"\b(?:said|says|wrote|reads|read aloud|message is|note is)\b", re.I
)


def phrase_start(text):
    """Find the latest spoken clause while keeping its quotation frame intact."""
    start = 0
    for match in _BOUNDARY.finditer(text):
        clause = text[start : match.end()].rstrip()
        prefix = text[: match.end()]
        if prefix.count('"') % 2 or prefix.count("“") > prefix.count("”"):
            continue
        # A quote at a token edge is distinct from the apostrophe inside I'm.
        single_open = len(re.findall(r"(?<!\w)['‘](?=\w)", prefix))
        single_close = len(re.findall(r"(?<=[\w.!?])['’](?!\w)", prefix))
        if single_open > single_close:
            continue
        if re.search(r"(?:\b(?:mr|mrs|ms|dr|st|vs)|\b[a-z])\.$", clause, re.I):
            continue
        # Spoken quotations may arrive without typographic quotation marks.
        if _ATTRIBUTION.search(clause) and not clause.endswith(("”", '"', "'", "’")):
            continue
        start = match.end()
    return start


class MarkedPlayback:
    rate = 24000

    def __init__(self, phrases=False, timing=None):
        self.phrases = phrases
        self.timing = timing
        self.turns = OrderedDict()
        self.chunks = deque(maxlen=256)
        self.cut_until = float("-inf")

    def clear(self):
        self.turns.clear()
        self.chunks.clear()
        self.cut_until = float("-inf")

    def interrupt(self, now):
        had_words = any(
            stamp <= now < stamp + samples / self.rate + 2
            and key in self.turns
            and self.turns[key].words
            for stamp, samples, key, _ in self.chunks
        )
        tail = self.cut_until
        self.clear()
        self.cut_until = max(tail, now + 2.0) if had_words else tail

    def _turn(self, key):
        if key not in self.turns:
            if len(self.turns) >= 8:
                self.turns.popitem(last=False)
            turn = _Turn()
            if self.timing is not None and self.timing.get("word_clock"):
                # One packet can schedule many word endpoints before playback begins.
                # Endpoints from the same packet share the cumulative transcript.
                turn.words = deque(maxlen=8192)
            self.turns[key] = turn
        return self.turns[key]

    def receive(self, key, byte_count):
        self._turn(key).received += byte_count // 2

    def words(self, key, text):
        turn = self._turn(key)
        if not text or len(text) > 8192:
            return
        if self.timing is None:
            self._append(turn, text, len(text), turn.received)
            return
        if turn.first_update is None:
            turn.first_update = turn.received
        previous = turn.words[-1].text if turn.words else ""
        args = (
            previous,
            text,
            turn.received / self.rate,
            turn.first_update / self.rate,
        )
        if self.timing.get("word_clock"):
            if previous == text:
                return
            updates = word_updates(*args)
        else:
            updates = [(text, timing_features(*args))]
        for prefix, features in updates:
            estimate = self.timing["bias"] + sum(
                a * b for a, b in zip(self.timing["weights"], features, strict=True)
            )
            previous_time = turn.words[-1].audible_at if turn.words else 0
            audible_at = max(previous_time, round(estimate * self.rate))
            self._append(turn, text, len(prefix), audible_at)

    def _append(self, turn, text, end, audible_at):
        start = phrase_start(text[:end]) if self.phrases else 0
        since = audible_at
        if turn.words and turn.words[-1].start == start:
            since = turn.words[-1].since
        turn.words.append(_Words(audible_at, text, start, since, end))

    def whole(self, key):
        """All the words of this turn that are known, spoken already or not."""
        turn = self.turns.get(key)
        return turn.words[-1].text if turn and turn.words else ""

    def unwritten(self, now, within=1.):
        """Seconds for which a turn without any words has been heard, now or until no longer ago than ``within``. A sneeze may never get a word."""
        stamp, samples, key, offset = next((c for c in reversed(self.chunks) if c[0] <= now), (-math.inf, 0, None, 0))
        if now - stamp - samples / self.rate > within or key not in self.turns or self.turns[key].words:
            return 0.
        return offset / self.rate + min(samples / self.rate, now - stamp)

    def schedule(self, key, stamp, samples):
        if key and samples:
            turn = self._turn(key)
            self.chunks.append((stamp, samples, key, turn.scheduled))
            turn.scheduled += samples

    def cue_phrase(self, key, quote):
        """Return the marked clause containing an unambiguous quote from this turn."""
        turn = self.turns.get(key)
        if not turn or not turn.words:
            return None
        text = turn.words[-1].text
        matches = list(re.finditer(r"(?<!\w)" + re.escape(quote.strip()) + r"(?!\w)", text, re.I))
        if len(matches) != 1:
            return None
        match = matches[0]
        start = phrase_start(text[:match.start() + 1])
        if start != phrase_start(text[:match.end()]):
            return None
        return start if self.phrases else 0

    def mark(self, key, phrase=0, gesture=""):
        # A deliberate request can reserve an accent before either the words
        # or the first audio packet has arrived for this turn.
        turn = self._turn(key)
        turn.expressed = True
        turn.last_phrase = phrase
        turn.last_gesture = gesture

    def just_finished(self, now, key, phrase, words, previous, *, limit):
        """Revalidate an in-flight reply on the last naturally ended packet.

        An interrupt clears both queues. A subsequent packet, more speech,
        a changed phrase, or an intervening gesture disqualifies this result.
        Never produce a new word observation from the playback tail.
        """
        if not self.chunks or key not in self.turns or not phrase:
            return False
        # The following turn may have arrived before its first packet is
        # scheduled. A future request can also reserve its own accent.
        if next(reversed(self.turns)) != key:
            return False
        stamp, samples, last_key, offset = self.chunks[-1]
        lag = now - (stamp + samples / self.rate)
        if key != last_key or not 0 <= lag <= limit:
            return False
        turn = self.turns[key]
        if (not turn.words or turn.received > turn.scheduled or turn.last_phrase >= phrase
                or turn.last_gesture != previous):
            return False
        latest = turn.words[-1]
        if latest.start != phrase or latest.audible_at > offset + samples:
            return False
        # Providers can deliver punctuation separately. Only trailing
        # punctuation may change after the worker received the words.
        closing = " .!?,;\n\r\t"
        return latest.text[phrase:latest.end].rstrip(closing) == words.rstrip(closing)

    def observation(self, now):
        for stamp, samples, key, offset in reversed(self.chunks):
            if stamp > now:
                continue
            elapsed = (now - stamp) * self.rate
            if key not in self.turns:
                return {}
            if elapsed >= samples:
                if elapsed - samples < 2 * self.rate and self.turns[key].words:
                    return {"playback_words_tail": True}
                return {}
            pos = offset + elapsed
            turn = self.turns[key]
            words = next((r for r in reversed(turn.words) if r.audible_at <= pos), None)
            start = words.start if words else 0
            result = dict(
                playback_turn=key,
                playback_turn_age=pos / self.rate,
                playback_words=words.text[start : words.end] if words else "",
                playback_gesture_done=turn.expressed,
            )
            if self.phrases:
                result.update(
                    playback_phrase=start,
                    playback_prior_words=words.text[:start] if start else "",
                    playback_words_age=(pos - words.audible_at) / self.rate
                    if words
                    else 0.0,
                    playback_previous_gesture=turn.last_gesture,
                    playback_phrase_age=(pos - words.since) / self.rate
                    if start
                    else pos / self.rate,
                    playback_gesture_done=turn.last_phrase == start,
                )
            return result
        return {"playback_words_tail": True} if now < self.cut_until else {}
