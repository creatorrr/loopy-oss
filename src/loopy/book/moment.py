"""A moment: one thing that happened to Loopy, with when, where, who was there and how it felt. Everything she remembers of her own life hangs on these.

    moments = Moments(shelf)
    moments.add(Moment(began=.., what="I won my first guessing game.", who=("Ada",), where="desk-1", facing=-40., pleased=.8))
    moments.here("desk-1"), moments.on(day), moments.with_("Ada"), moments.of("c-12")       what hangs together, the newest first
    moments.tell(room)                  those that everybody who is here may hear
    moments.forget({"m-3"})             gone, with its picture. Returns the pictures' files for whoever deletes them

Whoever knows a part writes that part, and nobody fills in what they do not know: the eyes and ears say who, the map says where, the log says how it felt, and the words are
written while she sleeps. What is not known stays empty, and she says so. They lie in ``moments.json`` in the folder of her book, on this computer. What goes to her store of
them is decided where the cards are (``night.py``).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime

from loopy.book.shelf import ANYONE

KINDS = ("happened", "dream", "made_up")  # only the first counts as her life


@dataclass(frozen=True)
class Moment:
    began: float  # seconds since 1970
    ended: float = 0.
    id: str = ""  # given when it is added
    kind: str = "happened"
    what: str = ""  # in her words, as "I". Empty until somebody has written it
    who: tuple = ()  # the names of those who were surely there
    strangers: bool = False  # whether anybody else was
    where: str = ""  # the place, by its name in her map
    facing: float | None = None  # which way it was, in degrees of that place and not of her body, to its left positive
    pleased: float | None = None  # -1 to 1, as it stood in the log then. Never guessed afterwards
    stirred: float | None = None  # 0 to 1
    because: str = ""
    picture: str = ""  # the name of its file in the album
    of: tuple = ()  # what it rests on: turns, lines of the log, cards, memories of her store
    hear: object = ANYONE  # or the names of those who may

    def __post_init__(self):
        if self.kind not in KINDS or not math.isfinite(self.began) or self.began <= 0:
            raise ValueError("A moment needs a kind and a time")
        for name, low, high in (("facing", -180., 180.), ("pleased", -1., 1.), ("stirred", 0., 1.)):
            value = getattr(self, name)
            if value is not None and not low <= value <= high:
                raise ValueError(f"{name} is not between {low:g} and {high:g}")
        object.__setattr__(self, "ended", max(self.began, self.ended))
        for name in ("who", "of"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if self.hear != ANYONE:
            object.__setattr__(self, "hear", tuple(self.hear))

    @property
    def day(self):
        return datetime.fromtimestamp(self.began).date()

    def same_day(self, at):
        """Whether it was on the day of ``at``, a time or a day as it is written. Midnight is where it was for whoever wrote that, and not where this computer is by now."""
        then = datetime.fromisoformat(at)
        return datetime.fromtimestamp(self.began, then.tzinfo).date() == then.date()

    @property
    def weight(self):
        """How much it stands out, 0 to 1. What nobody felt anything about counts little, and an unknown feeling counts as none."""
        return min(1., .6 * abs(self.pleased or 0.) + .4 * (self.stirred or 0.))


KNOWN = frozenset(f.name for f in fields(Moment))


class Moments:
    def __init__(self, shelf):
        self.shelf = shelf
        self.load()

    def load(self):
        self.all = [Moment(**{k: v for k, v in row.items() if k in KNOWN}) for row in self.shelf._file("moments", [])]

    @property
    def page(self):
        """Where ``loopy album`` writes the page that somebody at home looks at. It has the pictures in it with their lines, so it goes when one of them does, when a line is
        taken back and when somebody may not see one any more."""
        return self.shelf.folder / "album.html"

    def add(self, moment):
        """Kept at once. Gives it back with its number, which never comes again."""
        with self.shelf.change("moments") as rows:
            last = max((int(row["id"][2:]) for row in rows), default=0)
            last = max(last, max((int(i[2:]) for i in self.shelf.gone if i.startswith("m-")), default=0))
            moment = replace(moment, id=f"m-{last + 1}")
            rows.append(asdict(moment))
        self.all.append(moment)
        return moment

    def learn(self, ident, **parts):
        """What somebody has found out about it since. A part that is known already is only changed by whoever says so with ``over``."""
        over = parts.pop("over", False)
        with self.shelf.change("moments") as rows:
            row = next((r for r in rows if r["id"] == ident), None)
            if row is None:
                return None
            empty, known = {f.name: f.default for f in fields(Moment)}, {k: v for k, v in row.items() if k in KNOWN}
            old, new = Moment(**known), Moment(**known | {k: v for k, v in parts.items() if over or row.get(k) in (empty[k], [], None)})
            if new.picture and (old.hear != new.hear or old.what not in ("", new.what)):
                self.page.unlink(missing_ok=True)
            row.update(asdict(new))
        self.all = [new if m.id == ident else m for m in self.all]
        return new

    def _those(self, fits):
        return sorted((m for m in self.all if fits(m)), key=lambda m: -m.began)

    def here(self, place):
        return self._those(lambda m: place and m.where == place)

    def on(self, day):
        return self._those(lambda m: m.day == day)

    def with_(self, name):
        return self._those(lambda m: name.casefold() in (n.casefold() for n in m.who))

    def of(self, source):
        return self._those(lambda m: source in m.of)

    def tell(self, room):
        return self._those(lambda m: room.may_hear(m.hear))

    def forget(self, idents):
        """Those moments, and all that rest on them, on cards or on memories with these names."""
        idents = set(idents)
        with self.shelf.change("moments") as rows:
            lost = [r for r in rows if r["id"] in idents or idents & set(r["of"])]
            if any(r["picture"] for r in lost):
                self.page.unlink(missing_ok=True)
            rows[:] = [r for r in rows if r not in lost]
        gone = {r["id"] for r in lost}
        with self.shelf.change("gone") as out:
            out += [dict(id=i, why="forgotten", asked=0., state="erased") for i in sorted(gone) if i not in {g["id"] for g in out}]
        self.shelf.gone |= {i: dict(id=i, why="forgotten", asked=0., state="erased") for i in gone}
        self.all = [m for m in self.all if m.id not in gone]
        return [r["picture"] for r in lost if r["picture"]]
