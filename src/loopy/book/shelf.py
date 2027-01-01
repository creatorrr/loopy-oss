"""What Loopy knows from before today, as files on this computer. This is the only door to it, and it is always open: nothing here waits for a network.

    shelf = Shelf(folder)
    shelf.read("Ada", room)             the lines on Ada that everybody in the room may hear, the newest first
    shelf.find("Who won?", room)        [(how well it fits, line)] over all pages
    shelf.who_may(ids)                  who may hear what rests on these memories of her store
    shelf.forget(ids, why)              gone here. What her store has of it is asked back while she sleeps (``night.py``)

A folder has these files, for this user alone and in no repository:
    book.json    who is at home, who can read her store, which pages there are, and who may hear which memory of the store
    pages.json   the pages as they were last written from her store, a few short lines each, every line with the memories it rests on, and copies of the wiki's
    cards.json   what she has kept herself since, each with its way to the store: "waiting", "sending", "sent", or "here" for what never goes
    gone.json    what was to be forgotten: the store's name for it and how far that is. No word of it, but for something that has yet to be found there
    threads.json the threads of her store and of the wiki that are still open
    said.json    when she last brought something up
    over.json    which cards and memories tell of something that is over, a day that has passed or a promise that was kept. They come back when she is asked, and not by themselves
    moments.json what has happened to her (``moment.py``)
    visits.json  what her nights made of the last visits: how many turns, whether it was a heavy one, and for a week what was left out and why
    quiz.json    what she surely knows, asked once a week, quizzes.json how that went, and halt.json why nothing is written until somebody has looked (``quiz.py``)
    days/        the talk of a visit until it has become cards

One rule says who hears a line: whoever may is written on it, and it is told only while nobody else is there. And one says what goes to the store: only what
those may hear who can read there. What is for one person alone needs more: their face, now, and nobody beside them whom she can't name.
"""

from __future__ import annotations

import contextlib
import fcntl
import functools
import json
import math
import os
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from loopy.providers.talk_notes import alike, gist

ANYONE = "anyone"
RESTS_S = 21 * 86400.  # what she has brought up once is left alone for so long
TASTE = "Loopy's taste"  # a page that no night writes, for it was made with care and is in no list. Only new cards join it
MOST = 8  # lines of a page, and as many that are newer
DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
PASSES = re.compile(r"\b(?:(?:mon|tues|wednes|thurs|fri|satur|sun)day|today|tonight|tomorrow|yesterday|(?:this|that|last|next) (?:morning|afternoon|evening|night|week|weekend|month))\b", re.I)


def place():
    return Path.home() / "loopy-data/her-book"


@dataclass(frozen=True)
class Room:
    """Who is listening."""
    names: frozenset = frozenset()  # whoever is known, for certain
    strangers: bool = False  # whether anybody else is there
    face: bool = True  # whether it is a face that says so, now, and none beside it is without a name

    def may_hear(self, hear):
        return hear == ANYONE or bool(self.names) and not self.strangers and self.names <= set(hear) and (self.face or len(hear) > 1)


@dataclass(frozen=True)
class Line:
    text: str  # said to her, as "you"
    subject: str
    hear: object = ANYONE  # or the names of those who may
    of: tuple = ()  # the memories it rests on, by the store's name for them, or a card's
    bring: bool = False  # something to come back to with them


@functools.lru_cache(maxsize=10000)  # asked twice a second of every line there is
def dated(text, at, today):
    """"Ada's nervous about Friday's duel" is true until Friday, and what is over is only found out in the night after the next visit. So such a line says when it was told, and
    whether that day has passed: left to work it out, a voice model may wish somebody luck for a day that is long over."""
    if not (named := {w.casefold() for w in PASSES.findall(text)}):
        return text
    told = (datetime.fromisoformat(at) if type(at) is str else datetime.fromtimestamp(at)).date()
    ahead = {"tomorrow": 1, "next week": 13, "next weekend": 13, "next month": 61} | {name: (n - told.weekday()) % 7 or 7 for n, name in enumerate(DAYS)}
    over = told + timedelta(max(ahead.get(w, 0) for w in named)) < today
    return f"{text} (told on {told:%A, %-d %B}{', and that day is over' * over})"


def strictest(hears):
    """Who may hear something that is made of several things."""
    named = [set(h) for h in hears if h != ANYONE]
    return tuple(sorted(set.intersection(*named))) if named else ANYONE


class Shelf:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.load()

    # The files.

    def load(self):
        self.book = dict(home=[], reads=None, pages=[], ids={}) | self._file("book", {})
        self.pages, self.said = self._file("pages", {}), self._file("said", {})
        self.cards = [c for c in self._file("cards", []) if c["state"] != "unwanted"]
        self.gone = {row["id"]: row for row in self._file("gone", [])}
        self.threads = dict(hers="", wiki="") | self._file("threads", {})  # that are open there, so that nobody waits for one
        over = set(self._file("over", []))
        self.over = over | {i for card in self.cards if over & {card["id"], *card.get("ids", ())} for i in (card["id"], *card.get("ids", ()))}
        self.visits, self.halt = self._file("visits", []), self._file("halt", {})

    def _file(self, name, empty):
        try:
            return json.loads((self.folder / f"{name}.json").read_text())
        except FileNotFoundError:
            return empty

    def write(self, name, data):
        """All of it or nothing, also if the power goes."""
        new, file = self.folder / f"{name}.new", self.folder / f"{name}.json"
        new.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        new.unlink(missing_ok=True)
        with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
            json.dump(data, out, ensure_ascii=False, indent=1)
            out.flush()
            os.fsync(out.fileno())
        os.replace(new, file)

    @contextlib.contextmanager
    def change(self, name, empty=list):
        """The newest state of a file, to be changed in place. Two programs may want that at once."""
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (self.folder / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = self._file(name, empty())
            yield data
            self.write(name, data)

    @contextlib.contextmanager
    def awake(self):
        """Held as long as she is up, so that nobody sorts her memory meanwhile. Gives whether it was free."""
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (self.folder / "awake").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
            else:
                yield True

    # What is in them.

    def called(self, name):
        """The page about whoever or whatever goes by this name, or ""."""
        name = name.casefold()
        return next((p["subject"] for p in self.book["pages"] if name in (p["subject"].casefold(), *(a.casefold() for a in p.get("also", ())))), "")

    @property
    def people(self):
        return [p["subject"] for p in self.book["pages"] if p.get("person")]

    def lines(self, subject=None):
        """Everything there is, the newest first, without what was to be forgotten. A card counts until the page has been written from the store that has it, and one that is to stay
        close (``night.look_again``, ``night.hold``) or is on the page that nobody writes, as long as no line of the page says it."""
        today = date.fromtimestamp(time.time())
        for card in reversed(self.cards):
            for page in card["pages"]:
                there = self.pages.get(page, {})
                if subject in (None, page) and (card["state"] != "sent" or card["sent_at"] > there.get("made", 0) or (card.get("stays") or page == TASTE) and not any(set(card.get("ids", ())) & set(one["of"]) for one in there["lines"])):
                    said = card["line"] if "dream" in card else dated(card["line"], card["at"], today)
                    line = Line(said, page, _hear(card["hear"]), (card["id"], *card.get("ids", ())), card.get("bring", False))
                    if not self.gone.keys() & set(line.of):
                        yield line
        for page, row in self.pages.items():
            if subject in (None, page):
                for one in row["lines"]:
                    if not self.gone.keys() & set(one["of"]):
                        yield Line(dated(one["text"], row["made"], today), page, _hear(one["hear"]), tuple(one["of"]), one.get("bring", False))

    def read(self, subject, room):
        """The page, and as many cards that are newer. What her store never gets stays a card for good, and a few weeks of that would push the page out."""
        lines = [line for line in self.lines(self.called(subject) or subject) if room.may_hear(line.hear) and not self._is_over(line)]
        cards = [line for line in lines if line.of[:1] and line.of[0].startswith("c-")]
        return cards[:MOST] + [line for line in lines if line not in cards][:MOST]

    def _is_over(self, line):
        rests = {i for i in line.of if i.startswith(("c-", "M-"))}
        return bool(rests) and rests <= self.over

    def used(self, line, now=None):
        """Whether she has brought that up lately."""
        now = time.time() if now is None else now
        return any(now - self.said.get(ident, -math.inf) < RESTS_S for ident in line.of)

    def find(self, question, room):
        """By the words that say something. A rare one counts for more, and a name for whom the page is about."""
        lines, where = {(line.text, line.of): line for line in self.lines()}, {}
        for key, line in lines.items():
            for word in gist(f"{line.subject} {line.text}"):
                where.setdefault(word, set()).add(key)
        asked = {w: set().union(*(keys for k, keys in where.items() if alike(w, k))) for w in gist(question)}
        weight = {w: math.log((1 + len(lines)) / (.5 + len(keys))) for w, keys in asked.items()}
        fits = [(sum(weight[w] for w, keys in asked.items() if key in keys) / (sum(weight.values()) or 1), line) for key, line in lines.items() if room.may_hear(line.hear)]
        return sorted((row for row in fits if row[0] > 0), key=lambda row: -row[0])

    def who_may(self, ids):
        """Who may hear what the store has made of these memories. One that nobody here knows is for the people at home."""
        known = {ident: [_hear(hear)] for ident, hear in self.book["ids"].items()}
        for card in self.cards:  # and two of them may have become one memory there
            for ident in card.get("ids", ()):
                known.setdefault(ident, []).append(_hear(card["hear"]))
        home = _hear(self.book["home"])
        return strictest([hear for ident in ids if ident.startswith("M-") for hear in known.get(ident, [home])] or [home])

    # What is taken out.

    def forget(self, ids, why, listed=False):
        """Gone for everybody who reads here, from now on, with every line that rests on one of these memories or cards. Returns what has to be written down, as a function
        for a thread, and whether the store has some of it. A page is made anew from memories each time, so none of it comes back. ``listed``: it is so much that somebody at
        home has to say yes to it before the store is asked (``python -m loopy.book erase``)."""
        ids, now = set(ids), time.time()
        for more in ("ids", "of"):  # the cards of these memories, and then the dreams that are made of them
            ids |= {i for card in self.cards if ids & {card["id"], *card.get(more, ())} for i in (card["id"], *card.get("ids", ()))}
        rows = [dict(id=i, why=why, asked=now, state="listed" if listed else "asked") for i in sorted(ids) if i.startswith("M-") and i not in self.gone]
        unsure = [card for card in self.cards if card["id"] in ids and card["state"] == "sending"]  # nobody knows yet whether the store has it
        self.gone |= {row["id"]: row for row in rows}
        noted = {card.get("moment") for card in self.cards if card["id"] in ids}
        self.cards = [card for card in self.cards if card["id"] not in ids]

        def write():
            with self.change("gone") as gone:
                gone += [row for row in rows if row["id"] not in {g["id"] for g in gone}]
            with self.change("cards") as cards:
                cards[:] = [dict(card, state="unwanted", why=why) if card["id"] in ids else card for card in cards if card["id"] not in ids or card["state"] in ("sending", "unwanted")]
            with self.change("pages", dict) as pages:
                for page in pages.values():
                    page["lines"] = [line for line in page["lines"] if not ids & set(line["of"])]
            from loopy.book.moment import Moments
            moments = Moments(self)
            early = {m.id for m in moments.all if m.id in noted and not any(i.startswith("c-") for i in m.of)}  # the night was broken off before the moment had its card
            pictures = {m.id: m.picture for m in moments.all if m.picture and (m.id in ids | early or ids & set(m.of))}
            for name in pictures.values():  # the picture first, or the power might leave it without a moment to tell of it
                (self.folder / "album" / Path(name).name).unlink(missing_ok=True)
            moments.forget(ids | early)
            self._leave_out(ids)
            if pictures:  # and last what the album knows of them, since everything else has to go even if that file cannot be read. Her store may have a copy of its own
                from loopy.book.album import Album
                other = Shelf(self.folder)  # a list of its own, because she may be talking meanwhile
                Album(other).take_out(pictures, why, listed)
                self.gone |= other.gone
        return write, bool(unsure) or any(i.startswith("M-") for i in ids)

    def forget_about(self, what, by=(), others=False):
        """The same for something that is on no page here. Which memories of her store say it is found out while she sleeps, and until then nothing like it is told.
        ``by``: who wants that, since "my sister" is somebody else's when her store reads it. ``others``: what was on a page is gone, and this is about others that say it too. They are closed here, and at home somebody says yes before the store is asked."""
        row = dict(id=f"about-{time.time():.3f}", find=what, by=list(by), asked=time.time(), state="listed" if others else "asked")
        self.gone[row["id"]] = row

        def write():
            with self.change("gone") as gone:
                gone += [row] * (row["id"] not in {g["id"] for g in gone})
            self._leave_out()
        return write

    def _leave_out(self, ids=()):
        """What was left out at night is in words, too, and nobody can tell which of them they meant."""
        if self._file("visits", []):
            with self.change("visits") as rows:
                rows[:] = [dict(row, left=[], **(dict(made=[card for card in row["made"] if card["id"] not in ids]) if "made" in row else {})) for row in rows]

    def status(self):
        """Counts for the operator. No name and no word."""
        return dict(pages=len(self.pages), lines=sum(len(p["lines"]) for p in self.pages.values()), cards=len(self.cards), waiting=sum(c["state"] in ("waiting", "sending") for c in self.cards), forgotten=len(self.gone))


def _hear(value):
    return value if value == ANYONE else tuple(value)
