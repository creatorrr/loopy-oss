"""Looking for something in all talks, by what it means and by its words, and the rule on who may hear it.

    Finder(folder).search("What did I say about the raft?", who="Ada", when="last week", room=Room(..), asker="Ada")

Her book's rule holds here as well, and is kept here, before anything leaves this process: what was said is told only while everybody who is there now was also there then, and
what only one person knows of, only to their face. Whoever asks for their own words gets them in company, too. What was told in confidence, never. With somebody there whom she
doesn't know: nothing. And where nobody can tell who was there: nothing.
Whoever stands at the computer (``room`` None) sees the rest as well. What was said in confidence is only counted for them, but for what is their own.
"""

from __future__ import annotations

import math
import re
import time
from pathlib import Path

from loopy.history.base import PICTURES, WORDS, Base
from loopy.history.closed import alone
from loopy.history.visits import SOMEBODY
from loopy.history.when import span
from loopy.providers.talk_notes import LOOPY, alike, gist

AROUND_S = 30.  # what belongs to a line
SURE, FAIR = .65, .45  # how well something has to fit, and how well before it is shown as something that may be meant. In trials questions about nothing stayed below that, but for one
SURELY_SEEN, SEEN, STANDS_OUT = .13, .09, 2.5  # how like the words a picture has to be. In trials something large had about .16, something small .1, and what was on none of them up to .1. And how far
#                                                below the first of these it has to stand out from all others
TIMES = frozenset("other day days week weeks month months ago yesterday today tonight morning afternoon evening night weekend ever when exact exactly word words time times talk talked talking remember "  # what a question has and no answer does
                  "monday tuesday wednesday thursday friday saturday sunday".split())
SPOKEN = re.compile(r"\b(?:say|said|saying|tell|told|ask|asked|mention\w*|talk\w*|call(?:ed)?|answer\w*|promise\w*|joke\w*)\b", re.I)  # no picture shows what somebody said
MEANT, MANY = .6, 40  # how many of the words a line has to have before it is forgotten with them, and with more lines than so many whoever stands at the computer is asked first


def may_hear(line, room, asker=""):
    """Whether this may be told now."""
    if line["secret"] or not room.names or room.strangers:
        return False
    return room.may_hear(line["here"]) or bool(asker) and line["who"] == asker and asker in room.names and room.face


class Finder:
    def __init__(self, folder, words=None, pictures=None):
        from loopy.history.models import Pictures, Words
        self.base = Base(folder)
        self.words, self.pictures = words or Words(folder), pictures or Pictures(folder)

    def search(self, question, *, who="", when="", room=None, asker="", mine="", now=None, most=3):
        """dict(found=[..], sure=, hidden=, meant_time=): the lines that fit best, each with those around it that may be told as well, and with the picture nearest to it."""
        now = time.time() if now is None else now
        asker = asker if who == asker else ""  # Bruno, who sits beside Ada, would hear it as well, so only if she asks for what she said herself
        tell = (lambda line: may_hear(line, room, asker)) if room is not None else lambda line: not line["secret"] or bool(mine) and line["who"] == mine
        spoken = self.words([question], "query")[0].tolist()
        lines = self.base.read(f"SELECT * EXCLUDE (vector), array_inner_product(vector, ?::FLOAT[{WORDS}]) AS near FROM lines ORDER BY \"at\"", spoken)
        times = span(when, now) if when else None
        if not lines:
            return dict(found=[], sure=False, hidden=0, times=times)
        fits, hidden = self._fits(question, lines), 0
        seen = () if who or room is not None and SPOKEN.search(question) else self._seen(question, tell, times)
        candidates = []
        for n, line in enumerate(lines):
            if who and line["who"] != who and not (line["who"] == SOMEBODY and who != LOOPY) or times and not times[0] <= line["at"] <= times[1]:
                continue
            fit = fits[n] * (1. if len(gist(line["text"])) > 1 else .6) - .15 * (bool(who) and line["who"] == SOMEBODY)  # "Oh" may mean anything
            if fit < FAIR:
                continue
            if tell(line):
                candidates.append((fit, n))
            else:
                hidden += fit >= SURE
        candidates.sort(reverse=True)
        found, used = [], set()
        for fit, n in candidates:
            if n in used or len(found) == most or found and fit < .8 * found[0]["fit"]:
                continue
            around = [m for m in range(max(0, n - 2), min(len(lines), n + 3)) if m != n and lines[m]["visit"] == lines[n]["visit"] and -AROUND_S < lines[m]["s"] - lines[n]["s"] < AROUND_S and tell(lines[m])]
            used |= {n, *around}
            found.append(lines[n] | dict(fit=round(fit, 3), around=[lines[m] for m in around], stills=self._stills(lines[n], tell)))
        best = found[0]["fit"] if found else 0.
        shown = []
        for still in seen if best < SURE else ():  # a hat may be on every picture though nobody has said the word
            around = sorted((line for line in lines if line["visit"] == still["visit"] and abs(line["s"] - still["s"]) < AROUND_S and tell(line)), key=lambda line: abs(line["s"] - still["s"]))[:5]
            shown.append(dict(id=still["id"], visit=still["visit"], at=still["at"], s=still["s"], who="", text="", fit=round(still["near"], 3), around=around, stills=[still], frame=still["frame"],
                              film=still["film"], film_s=still["film_s"], sound="", sound_s=None))
        found = (shown + found)[:most]  # and such a picture says more than a line that hardly fits
        return dict(found=found, sure=best >= SURE, hidden=hidden, times=times)

    def _fits(self, question, lines):
        """How well each line answers, from 0 to 1: half by what it means, against how near lines are to a question that has nothing to do with them, and half by its words, of which a rare one
        counts for more."""
        near = [line["near"] for line in lines]
        middle = sum(near) / len(near)
        wide = max(.012, math.sqrt(sum((v - middle) ** 2 for v in near) / len(near)))
        asked, where = [w for w in gist(question) if w not in TIMES] or gist(question), [{*gist(line["text"]), line["who"].casefold()} for line in lines]
        every = {word for words in where for word in words}
        forms = {word: {k for k in every if alike(word, k)} for word in asked}
        there = {word: {n for n, words in enumerate(where) if words & forms[word]} for word in asked}
        weight = {word: math.log((1 + len(lines)) / (.5 + len(rows))) for word, rows in there.items()}
        total = sum(weight.values()) or 1.
        out = []
        for n, value in enumerate(near):
            means = max(0., min(1., ((value - middle) / wide - 1.) / 3.5))
            has = sum(w for word, w in weight.items() if n in there[word]) / total
            beside = sum(w for word, w in weight.items() if n not in there[word] and any(m in there[word] for m in (n - 1, n + 1) if 0 <= m < len(lines) and abs(lines[m]["s"] - lines[n]["s"]) < 15 and lines[m]["visit"] == lines[n]["visit"])) / total
            out.append(.5 * means + .5 * min(1., has + .4 * beside) if value is not None else 0.)
        return out

    def _seen(self, question, tell, times, most=3):
        """Pictures that show it, each from another minute."""
        wanted = " ".join(w for w in gist(question) if w not in TIMES) or question
        rows = self.base.read(f"SELECT * EXCLUDE (vector), array_inner_product(vector, ?::FLOAT[{PICTURES}]) AS near FROM stills", self.pictures.like(wanted).tolist())
        if len(rows) < 20:
            return []
        middle = sum(row["near"] for row in rows) / len(rows)
        wide = math.sqrt(sum((row["near"] - middle) ** 2 for row in rows) / len(rows)) or 1.
        out = []
        for row in sorted(rows, key=lambda row: -row["near"]):
            if row["near"] < SEEN or row["near"] < SURELY_SEEN and (row["near"] - middle) / wide < STANDS_OUT or len(out) == most:
                break
            if (not times or times[0] <= row["at"] <= times[1]) and tell(row | dict(who="")) and all(row["visit"] != other["visit"] or abs(row["s"] - other["s"]) > 60 for other in out):
                out.append(row)
        return out

    def _stills(self, line, tell):
        """What she saw nearest to a line, and what a second camera saw of her."""
        rows = self.base.read("SELECT * EXCLUDE (vector), frame IS NULL AS outside FROM stills WHERE visit = ? AND abs(s - ?) < 30 ORDER BY abs(s - ?)", line["visit"], line["s"], line["s"])
        return [row for outside in (False, True) if (row := next((r for r in rows if r["outside"] is outside), None)) is not None and tell(row | dict(who=line["who"]))]


# What is to be forgotten.

def about(asked, line, names=()):
    """How many of the words that somebody wants forgotten a line has, from 0 to 1. In "that parade of Bruno's" the name is not in the line but beside it, and where nobody can
    tell who said it, it may have been Bruno."""
    asked = [w for w in asked if w not in TIMES] or [*asked]
    beside = {line["who"].casefold(), *(names if line["who"] == SOMEBODY else ())} if {*asked} - {*names} else set()  # and a name alone is no thing of theirs
    return _shares(asked, {*gist(line["text"]), *beside})


def to_forget(base, wanted, before=math.inf):
    """The rows for ``closed.json``. ``wanted``: what (words, or "me"), who (their name, for "me"), ids (lines that she has just told) and texts (what went out of her book for it).
    What was said after that, ``before``, is something else."""
    lines = base.read("SELECT id, visit, s, ended, who, text, here FROM lines WHERE \"at\" < ? ORDER BY \"at\"", before)
    names, asked = {line["who"].casefold() for line in lines}, [set(gist(text)) for text in (wanted.get("what", ""), *wanted.get("texts", ())) if gist(text)]
    if wanted.get("me"):
        gone = [line for line in lines if line["who"] == wanted["me"] or any(alike(wanted["me"].casefold(), word) for word in gist(line["text"]))]
        stills = base.read("SELECT visit, s FROM stills WHERE list_contains(here, ?) AND \"at\" < ?", wanted["me"], before)
        return [_exact(line) for line in gone + _answers(lines, gone)] + [{"visit": row["visit"], "from": row["s"], "to": row["s"], "picture": True, "why": "forgotten"} for row in stills]
    gone = [line for line in lines if line["id"] in wanted.get("ids", ())]
    if asked:
        gone += [line for line in lines if any(about(words, line, names) >= MEANT for words in asked)]  # however many: she has said that it is gone
    all_words = set().union(*asked) - names if asked else set()

    def belongs(line, other):
        """Her "A raft that sings to the lake" goes with the raft."""
        words, there = set(gist(line["text"])), set(gist(other["text"]))
        return line["visit"] == other["visit"] and abs(line["s"] - other["s"]) < 20 and (_shares(words, there) >= .25 or bool(words & all_words))
    near = [line for line in lines if any(belongs(line, other) for other in gone)]
    return [_exact(line) for line in {line["id"]: line for line in gone + near}.values()]


def _answers(lines, gone):
    """What she said to these, until somebody else spoke. She likes to repeat what she was told."""
    ids, last, out = {line["id"] for line in gone}, None, []
    for line in lines:
        if line["who"] != LOOPY:
            last = line if line["id"] in ids else None
        elif last and line["visit"] == last["visit"] and line["s"] - last["ended"] < AROUND_S:
            out.append(line)
    return out


def _shares(words, there):
    return sum(any(alike(w, k) for k in there) for w in words) / len(words) if words else 0.


def _exact(line):
    return {"visit": line["visit"], "from": line["s"], "to": max(line["ended"], line["s"]), "line": True, "why": "forgotten"}


def tidy(folder):
    from loopy.history.build import carry_out
    if any((Path(folder) / "wanted").glob("*.json")):
        with alone(folder):
            return carry_out(folder)
    return 0
