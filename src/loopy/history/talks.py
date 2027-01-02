"""Her past talks for the app, with ``--history on``: a further source behind ``think_back``, which stays the only word for all of it.

    talks = Talks(folder, memory)
    memory.talks = talks                              ``Memory.run`` and ``Memory.forget`` ask it
    await talks.attend()                              for as long as Play runs
    await talks.look(args, room, asker)               a ``Found``, or None if there is nothing, or nothing that may be told here
    talks.forget(what, name, lines, texts)            a function that writes it down. It is carried out in the other process within a second

Which question goes where: how things are, who somebody is and what she thinks of it stand in her book and in her store, which have it in short and kept up to date. What was said, by
whom and when, word for word, only stands here. So a question for somebody's words or for a certain day comes here first, and any other only when the book has nothing.

Models and database run in a process of their own (``python -m loopy.history serve``), since neither has any business beside her motors, and so that whatever is wrong with
them stays there. The rule on who may hear what is kept in that process, so what may not be told never comes to the app.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from loopy.history.closed import write
from loopy.history.find import MEANT, about
from loopy.history.when import told
from loopy.paths import CHECKOUT_ROOT
from loopy.providers.gpt_context import excerpt
from loopy.providers.talk_notes import LOOPY, gist

LOG = logging.getLogger("loopy.history")
WAITS_S, STARTS_S = 3., 60.
WRITES_S = 20.
TEXT_BYTES = 300  # of the 500 that go to the voice at once. The rest is how to take it
LINE_BYTES = 150
THAT_S = 120.
WORDS = re.compile(  # what asks for words or for a day, and not for how things are
    r"\b(?:word for word|exact(?:ly)?|(?:the|my|your|his|her|their|own) words?|quote|literally)\b|\bwhat (?:\w+ ){1,3}(?:say|said|told|tell|ask|asked|call|called|answer|answered|mention|mentioned)\b"
    r"|\b(?:did|have|has|had) (?:\w+ ){1,2}(?:ever )?(?:say|said|tell|told|mention|mentioned|talk|talked|ask|asked)\b|\bwhen did\b|\bwhen (?:was|were) (?:\w+ ){1,4}(?:said|mentioned|talking)\b"
    r"|\b(?:talk|talked|talking|spoke|spoken|chat|chatted) about\b|\bthe (?:evening|day|night|morning|time) (?:with|when|we|that)\b", re.I)
SAID = "Word for word from back then. Tell the one thing they wanted, short, as it comes back to you. Quote it only if they want the words."
MAYBE = "From back then, and it may be about something else. If it doesn't answer them, you haven't got it, and you say so lightly."


def want(folder, row):
    """Written down at once and carried out by whoever opens the database next, so that a crash loses none of it."""
    out = Path(folder) / "wanted"
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    write(out / f"{time.time_ns()}.json", row)


@dataclass(frozen=True)
class Found:
    text: str
    tell: str
    sure: bool
    ids: tuple


class Talks:
    def __init__(self, folder, memory, *, command=None, clock=time.monotonic, wall=time.time):
        self.folder, self.memory, self.clock, self.wall = Path(folder), memory, clock, wall
        self.command = command or [sys.executable, "-m", "loopy.history", "--folder", str(self.folder), "serve"]
        self.process, self.waiting, self.n, self.ready = None, {}, 0, False
        self.last = deque(maxlen=12)  # (when, line) that she was given lately. What came in one answer has the same time
        self.writing = threading.Lock()
        self.names = {name.casefold() for name in memory.names()}
        self.unsaid = []  # words that were to be forgotten and may still be there for a moment
        self.poke, self.began, self.file = asyncio.Event(), wall(), self.folder / "turns" / f"{datetime.now():%Y%m%dT%H%M%S}.json"
        self.counts = dict(asked=0, found=0, forgotten=0, faults=0)

    # The process.

    async def attend(self):
        """Never ends by itself, and tells no more than that something is wrong: a service that breaks takes all of Play along."""
        reader = None
        try:
            reader = asyncio.create_task(self._run(), name="history")
            last, seen = self.clock(), frozenset()
            while True:
                try:
                    async with asyncio.timeout(1.):
                        await self.poke.wait()
                    self.poke.clear()
                    await self._ask(do="tidy")
                except TimeoutError:
                    pass
                if (now := frozenset(row["ident"] for row in self.memory.turns)) != seen and (seen - now or self.clock() - last > WRITES_S):  # what is taken back goes from the disk at once
                    last, seen = self.clock(), now
                    await asyncio.to_thread(self._write, self._turns())
        finally:
            self._write(self._turns())  # also if nothing is left of it, or a talk that was to be forgotten as a whole would come back out of its recording
            if reader is not None:
                reader.cancel()
            if self.process is not None and self.process.returncode is None:
                self.process.stdin.close()  # which it takes for the end, after what it is at
                try:
                    async with asyncio.timeout(4.):
                        await self.process.wait()
                except (TimeoutError, asyncio.CancelledError):
                    self.process.kill()
                    await self.process.wait()

    async def _run(self):
        env = {k: v for k, v in os.environ.items() if not re.search(r"KEY|TOKEN|SECRET", k)} | dict(PYTHONPATH=os.pathsep.join(filter(None, (str(CHECKOUT_ROOT / "src"), os.environ.get("PYTHONPATH")))), OMP_NUM_THREADS="2")
        for _ in range(3):  # once more if it dies, and then she does without
            try:
                self.process = await asyncio.create_subprocess_exec(*self.command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, env=env, limit=1 << 20)
                while line := await self.process.stdout.readline():
                    row = json.loads(line)
                    if "ready" in row:
                        self.ready = row["ready"]
                        LOG.log(logging.INFO if self.ready else logging.WARNING, "Her past talks: %s", {k: v for k, v in row.items() if k != "ready"})
                        if not self.ready:
                            return
                    elif (answer := self.waiting.pop(row["n"], None)) is not None and not answer.done():
                        answer.set_result(row)
            except (OSError, ValueError) as wrong:
                LOG.warning("Her past talks cannot be searched (%s)", type(wrong).__name__)
                return
            finally:
                self.ready = False
                for answer in self.waiting.values():
                    answer.cancel() if not answer.done() else None
                self.waiting.clear()
            self.counts["faults"] += 1
            LOG.warning("The search of her past talks has ended")
            await asyncio.sleep(2.)

    async def _ask(self, **ask):
        if not self.ready or self.process is None or self.process.returncode is not None:
            return None
        n = self.n = self.n + 1
        answer = self.waiting[n] = asyncio.get_running_loop().create_future()
        try:
            self.process.stdin.write((json.dumps(ask | dict(n=n)) + "\n").encode())
            async with asyncio.timeout(WAITS_S):
                await self.process.stdin.drain()
                row = await asyncio.shield(answer)
        except (TimeoutError, OSError, asyncio.CancelledError) as wrong:
            self.waiting.pop(n, None)
            if isinstance(wrong, asyncio.CancelledError) and not answer.cancelled():
                raise
            self.counts["faults"] += 1
            LOG.warning("Her past talks do not answer (%s)", type(wrong).__name__)
            return None
        if "fault" in row:
            self.counts["faults"] += 1
            LOG.warning("Something is wrong with her past talks (%s)", row["fault"])
            return None
        return row

    # What comes back.

    def first(self, args):
        """Whether this is a question for the talks before it is one for her book. Her helper knows, from whatever words, and says so with ``exact``."""
        return bool(args.get("said_by") or args.get("when") or (args["exact"] if "exact" in args else WORDS.search(args["question"])))

    async def look(self, args, room, asker=""):
        self.counts["asked"] += 1
        who = (args.get("said_by") or "").strip()
        who = LOOPY if who.casefold() in ("loopy", "you", "yourself", "she") else asker if who.casefold() in ("me", "i", "myself") else who and self.memory.shelf.called(who) or ""
        row = await self._ask(do="search", question=args["question"], who=who, when=args.get("when") or "", names=sorted(room.names), strangers=room.strangers, face=room.face, asker=asker, now=self.wall())
        if not row or not row["found"]:
            return None
        lines = [line | dict(around=[other for other in line["around"] if not self._unsaid(other)]) for line in row["found"] if not self._unsaid(line)]
        if not lines:
            return None
        found = Found(self._told(lines), SAID if row["sure"] else MAYBE, row["sure"], tuple(r["id"] for line in lines for r in (line, *line["around"])))
        now = self.clock()
        self.last += [(now, line) for n, line in enumerate(lines) if n == 0 or line["text"] and excerpt(line["text"], LINE_BYTES) in found.text]  # what there was no room for she doesn't know
        self.counts["found"] += 1
        return found

    def _told(self, lines):
        """The best line with what was said around it, and others while there is room. She is "you" in it."""
        text = ""
        for line in lines:
            rows = sorted([row for row in (line, *line["around"]) if row["text"]], key=lambda row: row["s"])
            here = min(range(len(rows)), key=lambda n: abs(rows[n]["s"] - line["s"]), default=0)
            for some in (rows[max(0, here - 1):here + 2], rows[here:here + 2], rows[here:here + 1]):  # as much around it as there is room for
                said = " ".join(f"{'You' if row['who'] == LOOPY else row['who'].capitalize()}: “{excerpt(row['text'], LINE_BYTES)}”" for row in some)
                when = told(line["at"], self.wall())
                piece = f"{when[0].upper()}{when[1:]}{'' if line['text'] else ' you saw something like it'}. {said}".strip()
                if piece and len(f"{text} {piece}".encode()) <= TEXT_BYTES:
                    text = f"{text} {piece}".strip()
                    break
            else:
                if text:
                    break
                text = excerpt(piece, TEXT_BYTES)
        return text

    # What is let go.

    def _unsaid(self, line):
        return any(about(gone, line, self.names) >= MEANT for gone in self.unsaid)

    def lately(self):
        return [line for at, line in self.last if self.clock() - at < THAT_S]

    def forget(self, what="", *, me="", that=False, texts=()):
        """``that``: what she has just told out of an old talk. Returns what is left to do on the disk. From now on nothing like it is told any more."""
        lately = [line for at, line in self.last if at == self.last[-1][0]] if that and self.lately() else []
        if not (gist(what) or me or lately or texts):
            return None
        row = dict(what=what, me=me, ids=[line["id"] for line in lately], texts=[*texts])
        self.unsaid += [words for text in (what, *texts, *(line["text"] for line in lately), me) if (words := gist(text))]
        self.last.clear()
        self.counts["forgotten"] += 1
        loop = asyncio.get_running_loop()

        def write_down():
            want(self.folder, row)
            loop.call_soon_threadsafe(self.poke.set)
        return write_down

    # What becomes of this talk.

    def _turns(self):
        """Who said what, who was there and what was in confidence, as only the app knows it. What was taken back in the talk is no longer in it, and by that ``build`` knows to leave it out."""
        ahead = self.wall() - self.clock()
        rows = [dict(who=r["who"], at=datetime.fromtimestamp(r["at"] + ahead).astimezone().isoformat(timespec="milliseconds"), text=r["text"], cut=r["cut"], here=r["here"], strangers=r["strangers"], secret=r["secret"]) for r in self.memory.turns]
        return dict(began=self.began, written=round(self.wall()), turns=rows)

    def _write(self, data):
        try:
            with self.writing:
                self.file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                write(self.file, data)
        except OSError as wrong:
            self.counts["faults"] += 1
            LOG.error("This talk could not be written down (%s)", type(wrong).__name__)

    def status(self):
        return dict(self.counts, ready=self.ready)
