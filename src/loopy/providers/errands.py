"""What Loopy set out to find out or to see and hasn't yet, for ``--will on``. It outlives a lost connection, and what she wanted herself a nap and a night, too.

    errands = Errands(folder)                      one for the whole of Play. Without a folder nothing is written down
    errand = errands.begin(wish, name, args, ..)   what she wanted, in her words, and the call that was to bring it
    errands.missed(errand, "nobody answered")      it stays open, and how far it got
    errands.over(errand)                           it is done, or nobody wants it any more
    errands.broken(wake)                           those that somebody waits for and that a lost connection has cut off
    errands.oldest()                               the next one of hers to take up again, or to let go of
    errands.forget()                               all of them. Nobody weighs which of them somebody meant

Nobody has to tell it anything: the app knows itself what was wanted, how far that got and when it is done. What others asked for is over once she has slept, unless its
answer was still on its way and that is no more than five minutes ago. (After an
idea in github.com/thomas-yanxin/YRobot, whose model writes its unfinished task down itself.)
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

LOG = logging.getLogger("loopy.errands")
MOST, TRIES, DAYS = 5, 2, 3  # so many are open at the most, each is taken up again so often, and after so many days nobody cares
WAITED_S = 300.  # when the net is gone she falls asleep and has to be woken. Whoever does that so soon still waits for the answer


@dataclass(eq=False)
class Errand:
    wish: str
    name: str  # the function that was to bring it, and with what
    args: dict = field(default_factory=dict)
    hers: bool = True  # or somebody has asked for it
    began: float = 0.  # seconds since 1970
    wake: int = 0
    far: str = "on its way"
    tries: int = 0
    private: bool = False  # it has a name in it or something else that is nobody's business, so it stays out of the file

    @property
    def done(self):
        """How anybody can tell that it is."""
        return "she has the answer" if self.looks_up else "she has seen it"

    @property
    def looks_up(self):
        from loopy.providers.gpt_tools import LOOKS_UP
        return self.name in LOOKS_UP


def whole(errand):
    """Whether everything in it is what it should be. Somebody may have had the file open, and a wrong one must not keep her from waking up."""
    kinds = dict(wish=str, name=str, args=dict, hers=bool, began=(int, float), wake=int, far=str, tries=int, private=bool)
    return all(isinstance(getattr(errand, key), kind) for key, kind in kinds.items()) and errand.looks_up | (errand.name == "find_object")


def private_place():
    return Path.home() / ".local/share/loopy/errands"


class Errands:
    def __init__(self, folder=None, wall=time.time):
        self.file, self.wall, self.open = folder and Path(folder) / "open.json", wall, []
        self.will = None  # the ``her_will.Will`` of the newest connection, so that the next one knows how the evening went
        try:
            rows = json.loads(self.file.read_text()) if self.file else []
            self.open = [errand for row in rows if whole(errand := Errand(**row))]
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, RecursionError) as wrong:
            LOG.warning("Her errands cannot be read (%s)", type(wrong).__name__)
        self.woke(None)

    def begin(self, wish, name, args, *, hers, wake=0, private=False):
        """The same thing wanted again is the same errand."""
        found = next((e for e in self.open if (e.name, e.args) == (name, args)), None)
        if found is None:
            found = Errand(" ".join(wish.split())[:160], name, dict(args), hers, self.wall(), wake, private=private)
            self.open = [*self.open, found][-MOST:]
        found.far = "on its way"
        self._write()
        return found

    def missed(self, errand, why):
        errand.far = why
        self._write()

    def over(self, errand):
        if errand in self.open:
            self.open.remove(errand)
            self._write()

    def broken(self, wake):
        return [e for e in self.open if not e.hers and e.wake == wake and e.looks_up]

    def oldest(self):
        return next((e for e in self.open if e.hers and e.far != "on its way"), None)

    def woke(self, wake):
        """She has slept, or the connection is a new one. Nothing is on its way any more."""
        for e in self.open:
            if not e.hers and wake is not None and e.far == "on its way" and self.wall() - e.began < WAITED_S:
                e.wake = wake
        kept = [e for e in self.open if (e.hers or e.wake == wake) and self.wall() - e.began < DAYS * 86400]
        for e in kept:
            e.far = "the line broke before anything came" if e.far == "on its way" else e.far
        if kept != self.open:
            self.open = kept
            self._write()

    def forget(self):
        self.open = []
        if self.will is not None:
            self.will.forgot()
        self._write()

    def status(self):
        return dict(open=len(self.open), hers=sum(e.hers for e in self.open))

    def _write(self):
        if self.file is None:
            return
        rows, new = [asdict(e) for e in self.open if e.hers and not e.private], self.file.with_suffix(".new")
        try:
            if not rows:
                for file in (new, self.file):
                    file.unlink(missing_ok=True)
                return
            self.file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            new.unlink(missing_ok=True)
            with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
                json.dump(rows, out)
            os.replace(new, self.file)
        except OSError as wrong:
            LOG.warning("Her errands are not written down (%s)", type(wrong).__name__)
