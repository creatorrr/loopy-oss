"""What each line is for, from a reader's chances for its words so far."""

from __future__ import annotations

import re
from dataclasses import dataclass

SILENT_S = 0.3  # without a voice this long, a line has paused or ended
PAUSE_S = 1.0  # a pause this long, beyond the time it takes to recognise a word, ends a line that leaves nothing open
LAST = frozenset({"joke", "punchline"})  # their point is the end, so knowing it early must not spoil it
GAME = frozenset({"lost", "won"})  # "You lost ..." may go on with a feather, and Loopy sulks for long. So it counts once they have said it all
# A kind sentence may begin like a refusal. Then its first words are bad news to the reader, and two words later they are none, but by then she has sunk.
# So sadness counts once the sentence is over, unless a word in it leaves no doubt.
HEAVY = frozenset({"bad_news"})
PLAINLY_SAD = re.compile(r"\b(?:died|dead|dying|death|die|funeral|passed away|killed|cancer|tumou?r|hospital|surgery|accident|stroke|heart attack|miscarr\w+|sick|ill|crying|cried|heartbroken|"
                         r"fired|laid off|divorce\w*|broke(?:n)? up|dumped|robbed|stolen|lost (?:my|our|his|her|the)|put (?:him|her|it) (?:down|to sleep)|terrible|awful|horrible|worst|sad|depressed|lonely)\b", re.I)
ENDED = re.compile(r"(?:[!?]|(?<!\.)\.)[\"'”’]*$")


@dataclass(frozen=True)
class Reading:
    """One line as understood by one pass over it. A reader is anything that gives these for the moment a pass looked."""

    begun: float
    own: bool
    chances: dict[str, float]  # of each act it knows, summing to one


class Meanings:
    """What each line is for, once that is likelier than ``sure``. ``Watcher`` asks it what a line means."""

    def __init__(self, sure=0.6):
        self.sure, self.lines = sure, {}

    def land(self, readings, t):
        for r in readings:
            act, p = max(r.chances.items(), key=lambda c: c[1])
            line = next((v for (own, b), v in self.lines.items() if own == r.own and abs(b - r.begun) < 0.06), None)
            if line is None:
                continue
            if line["act"] in GAME and act != line["act"]:
                line["act"] = ""
            if p < self.sure:
                continue
            if act != line["act"]:
                line.update(act=act, known=t, p=p, felt=None)
            line["p"] = max(line["p"], p)  # the same with more words behind it is surer, and no news

    def hear(self, begun, own, over, t, words=""):
        """A line is in the air at ``t``, or just ``over``. ``words`` are what there is of it so far."""
        line = self.lines.setdefault((own, begun), dict(act="", known=0.0, p=0.0, over=None, felt=None))
        line["over"] = line["over"] or (t if over else None)
        if line["act"] in HEAVY and line["felt"] is None and (own or line["over"] is not None or ENDED.search(words.strip()) or PLAINLY_SAD.search(words)):
            line["felt"] = t

    def __call__(self, begun, now, own):
        """(act, seconds since it was understood, how sure), or "" while it is not."""
        line = next((v for (mine, b), v in self.lines.items() if mine == own and abs(b - begun) < 0.02), None)
        if line is None or not line["act"]:
            return "", 0.0, 0.0
        if line["act"] in HEAVY:
            return ("", 0.0, 0.0) if line["felt"] is None else (line["act"], now - line["felt"], line["p"])
        waits = line["act"] in LAST or not own and line["act"] in GAME
        if waits and line["over"] is None:
            return "", 0.0, 0.0
        return line["act"], now - (max(line["known"], line["over"]) if waits else line["known"]), line["p"]


def told(words, quiet, hush):
    """Whether a joke is over. It comes in two parts, and the silence after a question or a "because..." is not its end."""
    second = re.search(r"[.?!…][\"'”’]?\s+\S", words) is not None
    return hush and second or quiet > PAUSE_S and not words.endswith(("?", "...", "…"))
