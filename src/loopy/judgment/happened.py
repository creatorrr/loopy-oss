"""What has just happened, in one list that everybody writes to and everybody reads.

    happened.note("body", "turned to her left", at)      written when it is done or has really begun, and not when it is planned
    happened.now("eyes", "two people are in view", at)  how things stand. It is written down once it has been so for two seconds
    happened.stamped("helper")     what is new to this reader, each line with the time of day to the second
    happened.lately(now)           the last of it in words alone, for the quick decision
    happened.claim(..)             whether nobody has done just this a moment ago. So her words and theirs do not make two movements

It holds a minute, in memory, and no pictures: a picture is its number and what is on it. Whoever writes here tells nobody else.
What the voice hears of it, it hears as before, without times, since everything that is pushed to her can make her talk.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta

KEEP_S = 60.
STAYS_S = 2.
CLAIM_S = 6.  # so long one movement stands for everything that asked for it
FEW = 4  # lines for the quick decision


@dataclass(frozen=True)
class Note:
    number: int
    at: float
    wall: datetime
    who: str  # body, eyes, ears, voice, helper, book, or decision
    what: str
    picture: int | None = None

    def __str__(self):
        return f"{self.wall:%H:%M:%S} {self.who} {self.what}" + (f" (picture {self.picture})" if self.picture is not None else "")


class Happened:
    def __init__(self, wall=datetime.now):
        self.wall, self.notes, self.count, self.state, self.read, self.claims = wall, deque(maxlen=256), 0, {}, {}, {}

    def note(self, who, what, at, *, ago=0., picture=None):
        """The same said twice in a row by the same one is one line."""
        what = " ".join(str(what).split())[:200]
        last = next((n for n in reversed(self.notes) if n.who == who), None)
        if not what or last is not None and last.what == what and at - last.at < CLAIM_S:
            return None
        self.count += 1
        self.notes.append(Note(self.count, at - ago, self.wall() - timedelta(seconds=ago), who, what, picture))
        while self.notes and at - self.notes[0].at > KEEP_S:
            self.notes.popleft()
        return self.notes[-1]

    def now(self, who, what, at):
        known, since, told = self.state.get(who, ("", at, ""))
        if what != known:
            known, since = what, at
        elif what and what != told and at - since >= STAYS_S:
            told = what
            self.note(who, what, at)
        self.state[who] = known, since, told

    def stamped(self, reader, *, among=None):
        """Lines that this reader has not had yet."""
        since, self.read[reader] = self.read.get(reader, 0), self.count
        return [str(n) for n in tuple(self.notes) if n.number > since and (among is None or n.who in among)]

    def lately(self, now, back=20.):
        """[(who, what)] without times, of what her body does and what is seen and heard. This goes to another house than the talk: whom her book knows and what somebody
        has looked up is not in it."""
        return [(n.who, n.what) for n in tuple(self.notes) if now - n.at < back and n.who in ("body", "eyes", "ears")][-FEW:]

    def claim(self, what, by, now):
        """True for the first that wants just this done, and for the same one again. After "left" and then "right" nobody has "left" any more."""
        self.claims = {k: v for k, v in self.claims.items() if now - v[1] < CLAIM_S}
        if what in self.claims and self.claims[what][0] != by:
            return False
        self.claims = {k: v for k, v in self.claims.items() if k[0] != what[0]} | {what: (by, now)}
        return True

    def undone(self, what):
        """Nothing came of it, so whoever wants it may try."""
        self.claims.pop(what, None)
