"""Loopy is curious, for ``--curious``: she reads a little when nobody needs her, wonders about what she doesn't know, and now and then asks. The large rest of it stays in her head.

    host.curious = Curious(library, memory, facts, tell, asks=True, ..)      one for the whole of Play
    await host.curious.attend()                                             for as long as Play runs
    services["curious"] = wear(host, policy, key, "on")                     all of it, tied to the app. "reads": she never asks, nor comes out with anything by herself

WONDERING. Some minutes into a talk, and when it has gone on for as long again, ``wonder.think`` gets its last lines without anybody's name and gives a few things that she doesn't know and would love to.
Her own memory is asked first, this computer's and then her store. What it answers, what is dull and what is nosy dies there, and nobody hears of it. What the world knows her helper finds out. What
only people know waits for a pause that is really one (``pause.py``).

ASKING. At most two questions in a session, eight minutes apart, three in a day, none in the first four minutes, and none any more that day once one was left lying. She has the dignity of somebody with a private life: whoever is
asked twice in a quarter of an hour is being interviewed, and one question that is remembered is worth more than five. No question is ever asked again. The answer becomes a moment of hers, out of which her
night makes a memory, as it does with everything that people tell her.

READING. ``library`` has a few true pieces ready. She reads one when she daydreams or it has been quiet for long, and her body shows no more than that: it is the daydream that she would have had anyway, so nothing here moves her. At the
latest she reads before she falls asleep. Then the voice has it, with where it is from, for when it fits. What stays with her for good is decided at night (``reading.keep``).

A day of all that costs at most ``USD``. Whatever goes wrong is told once, without a word of what it was about, and she goes on without.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import math
import random
import time
from datetime import datetime
from typing import NamedTuple

from loopy.book.memory import CONFIDED, shares
from loopy.book.moment import Moment, Moments
from loopy.book.shelf import ANYONE
from loopy.curious import reading
from loopy.curious.pause import PAUSE_S, Facts, asks, rests_until, why_not
from loopy.curious.wonder import PEOPLE, WORLD, Names, nameless, second_look, think
from loopy.providers.gpt_context import APPEND_BYTES, encode, excerpt
from loopy.providers.talk_notes import AWAY_S as DAY_S
from loopy.providers.talk_notes import LOOPY, bare

LOG = logging.getLogger("loopy.curious")
EVERY_S = .5
USD = .12  # a day, and her night has some three cents more to decide what stays
AWAY_S = 3.  # whoever has had no eyes for her for so long is busy with something else, though it's quiet. She waits until they look up
THINKS_S, THINKS_APART_S, THINKS = 150., 420., 3  # after waking, and between two times that she wonders about a talk, and how often in one visit
NEW = 6  # lines that nobody has wondered about yet
ALONE_S = 240.  # and when nobody talks for so long, once, out of nowhere
ASKS_BACK = 3  # so many of them are worth a question to her store each time, whose day has an end, too
FINDS = 2  # things that her helper finds out in one visit
BRINGS_S, AGAIN_S, STOCK, DAILY = 45., 900., 3, 3  # so long after waking there may be something new to read, and if nobody was reached once more, so many pieces are ready at the most, and she reads no more in a day
READS_APART_S, QUIET_S, IDLE_S = 240., 20., 90.  # between two that she reads, and nobody has said a word for so long in a daydream, or without one
FRESH_S = 2 * 86400.  # what she read yesterday she may still come out with today
FIRST_S, APART_S, OPENS, A_DAY = 240., 480., 2, 3  # as is said above
OWN_S = 1.  # somebody has just drawn breath, and nothing of what they say is written down yet
EARLY_S, WAITS_S = 6., 2.  # the decision model is asked so long before a pause is long enough, and nobody waits longer for it after that
LOOKS = 40  # turns that she looks back over. In a long visit there are hundreds, and it all happens beside her movements
TELLS = 1  # in one visit she begins with something that she has read only once
ANSWERS_S, BEGINS_S, THINKS_IT_OVER_S = 60., 12., 8.  # an answer comes within that, she begins to ask within that, and after so much silence they have said it
TOLD = .4  # so many of the words of a piece in what she says make it told
KNOWS_S = 4.  # a new voice has other things to hear first
ASKED = 200  # questions that are remembered, so that none comes again
LIKES = 10  # lines of her taste that go along, other ones each time
NOT_NOW = {"no", "nope", "not now", "later", "don't know", "i don't know", "no idea", "what", "sorry", "huh", "never mind"}
READ = "[APP NOTES] You've just read, by yourself: {text} ({source}{day}){felt} It's yours: the good part once, your own way, if the talk leads there or somebody asks what you've been up to."
FOUND = "[APP NOTES] You'd been wondering: “{wondered}” Your helper has found out: {text} ({source}{day}){felt} It's yours: the good part once, your own way, if the talk leads there."
FELT = " You thought: “{}”"
ASK = "You've been wondering, and only {who} can tell: “{question}” Ask that now, short, your own way, like somebody who really wants to know. No reason, no apology, nothing after it. Then wait as long as it takes. If they'd rather not, fine."
TELL = "It's quiet, and this moment is yours. Come out with what you've read: {about}, from {source}. The good part first, one or two short sentences, half to yourself, and where you have it from. No question behind it."
OPEN = dict(  # for the quick decision model, if there is one that may read along
    over=dict(type="noul", instructions="The talk has come to rest. Nobody is still thinking about an answer, looking for words, doing what they have just announced, or waiting for something that Loopy owes them."),
    light=dict(type="noul", instructions="The mood allows for a light question from a friend. Nobody is sad, cross, worried, in a hurry or telling something serious."))


def note_of(row):
    """What the voice gets of it. If that is too much for one piece, what she thought goes first."""
    for felt in (FELT.format(row["felt"]) if row["felt"] else "", ""):
        note = (FOUND if row.get("wondered") else READ).format(**row | dict(day=f", {row['day']}" if row["day"] else "", felt=felt))
        if len(note.encode()) <= APPEND_BYTES:
            return note
    return excerpt(note, APPEND_BYTES)


class Asked(NamedTuple):
    wonder: object
    at: float
    n: int  # so many turns there were


class Curious:
    def __init__(self, library, memory, facts, tell, *, asks=True, names=lambda: (), room=lambda: (), aside=lambda ident: False, revision=lambda: 0, decider=None, clock=time.monotonic, wall=time.time, rng=None):
        """One for the whole of Play, on the host's loop. ``facts()`` gives (``pause.Facts``, which voice it is, whether she daydreams, whether she is awake), and ``tell(content, response)`` hands something to the voice and says whether it was taken."""
        self.library, self.memory, self.facts, self.tell, self.speaks_up, self.clock, self.wall = library, memory, facts, tell, asks, clock, wall
        self.names, self.room, self.aside, self.revision, self.decider, self.rng = names, room, aside, revision, decider, rng or random.Random()
        self.keeps, self.shelf = memory.keeps, memory.shelf
        rows, wonders = self.shelf._file("reads", []), self.shelf._file("wonders", [])
        self.rows, self.before = [dict(row) for row in rows], [dict(row) for row in wonders]  # what she has read or could, and what she has wondered about, asked or found
        self.open, self.work, self.tasks = [], None, set()
        self.brought, self.tried_at = max((row["brought"] for row in rows if not row.get("wondered")), default=0.), -math.inf  # when there was last something new to read, and when that was last tried
        self.voice, self.voice_at, self.gave, self.compared = None, -math.inf, set(), 0  # which voice, since when, what it has, and with how many turns that was compared
        self.up, self.wrong, self.seen = False, set(), self._seen()
        self.found, self.moments = set(), {}  # what this visit has left on the disk: readings that answer a question of hers, and {a moment's id: the turns it tells of}
        self.counts = dict(wondered=0, dropped=0, asked=0, answered=0, found=0, read=0, told=0)
        self.wakes()

    def wakes(self):
        self.thought_at, self.thoughts, self.alone, self.finds, self.heard = -math.inf, 0, False, 0, len(self.memory.turns)
        self.opened_at, self.opens, self.tells, self.asked, self.looked = -math.inf, 0, 0, None, None
        self.read_at, self.thought = -math.inf, []  # and every question of this visit, also those that nobody ever hears
        if (turns := self.memory.turns) and self.clock() - turns[-1]["at"] > DAY_S:  # it is another day, and nothing of the last one is taken back by it
            self.found, self.moments, self.before = set(), {}, [{k: v for k, v in row.items() if k != "new"} for row in self.before]

    # What there is.

    def _today(self, at):
        return datetime.fromtimestamp(at).date() == datetime.fromtimestamp(self.wall()).date()

    @property
    def unread(self):
        return [row for row in self.rows if not row["read"]]

    @property
    def untold(self):
        """What she may still come out with, the newest first."""
        return [row for row in reversed(self.rows) if row["read"] and not row["told"] and self.wall() - row["read"] < FRESH_S]

    def _talk(self, since=0):
        """What was said around her, without what is for one person's ears alone and what they said to each other."""
        return [row for row in self.memory.turns[since:] if not row["secret"] and not self.aside(row["ident"])]

    def _likes(self):
        from loopy.book.shelf import TASTE
        lines = [line["text"] for line in self.shelf.pages.get(TASTE, dict(lines=[]))["lines"] if line["hear"] == ANYONE]
        private = [name.casefold() for name in self.names()]
        lines = [line for line in lines if not any(name in line.casefold() for name in private)]
        return self.rng.sample(lines, min(LIKES, len(lines)))

    # The loop.

    async def attend(self):
        try:
            while True:
                await asyncio.sleep(EVERY_S)
                try:
                    self.step()
                except Exception as wrong:  # a service that ends takes all of Play along
                    self._trouble("step", wrong)
        finally:
            if self.work is not None:
                self.work.cancel()
                await asyncio.gather(self.work, return_exceptions=True)
            await asyncio.gather(*self.tasks, return_exceptions=True)
            if self.decider is not None:
                await self.decider.close()

    def step(self):
        now, (facts, voice, dreams, awake) = self.clock(), self.facts()
        if awake and not self.up:
            self.wakes()
        if self.up and not awake:
            self._begin(self._before_sleep())
        self.up = awake
        for part in (self._forgets, self._keeps_her_informed, self._tells, self._answers, self._wonders, self._brings, self._reads, self._opens):
            try:
                part(now, facts, voice, dreams)
            except Exception as wrong:
                self._trouble(part.__name__, wrong)

    def _trouble(self, where, wrong):
        if where not in self.wrong:
            self.wrong.add(where)
            LOG.error("Something is wrong with her curiosity: %s (%s). She goes on without", where, type(wrong).__name__)

    def _begin(self, work):
        """One thing at a time, and nothing waits for it. What cannot be begun now is begun later."""
        if self.work is not None and not self.work.done():
            work.close()
            return False

        async def run():
            try:
                await work
            except Exception as wrong:
                self._trouble(work.__name__, wrong)
        self.work = asyncio.create_task(run(), name="curious")
        return True

    async def _write(self, change, *args, **parts):
        """On the disk, if anything of today is to be kept there."""
        return await asyncio.to_thread(change, self.shelf, *args, **parts) if self.keeps else None

    # What was to be forgotten.

    def _seen(self):
        return self.memory.era, self.revision(), len(self.shelf.gone)

    def _forgets(self, now, *_):
        """Nobody weighs whether one of them came of what was to go: all that is open goes, and what this visit has left on the disk. Only an answer stays that is still in the talk."""
        if (seen := self._seen()) == self.seen:
            return
        self.seen, today = seen, {row["id"] for row in self.before if row.get("new")}
        self.open, self.asked, self.thought = [], None, []
        there = {row["ident"] for row in self.memory.turns if not row["secret"]}
        found, lost = self.found, {ident for ident, turns in self.moments.items() if not turns <= there}
        self.found, self.moments = set(), {ident: turns for ident, turns in self.moments.items() if ident not in lost}
        self.rows = [row for row in self.rows if row["id"] not in found]
        self.before = [row for row in self.before if row["id"] not in today]
        if self.work is not None and not self.work.done():
            self.work.cancel()  # something of it may be in there
            self.work = None
        for ids, drop in ((today, _drop), (found, reading.drop), (lost, lambda shelf, ids: Moments(shelf).forget(ids))):
            if ids and self.keeps:
                self._later(self._write(drop, ids))

    # What the voice knows.

    def _keeps_her_informed(self, now, facts, voice, _):
        if voice != self.voice:
            self.voice, self.voice_at, self.gave = voice, now, set()
        if voice is None or now - self.voice_at < KNOWS_S:
            return
        for row in self.untold[:3]:
            if row["id"] not in self.gave and row.get("felt") is not None:
                if self.tell(note_of(row), False):
                    self.gave.add(row["id"])
                return

    def _tells(self, now, *_):
        """What she has come out with isn't news any more."""
        if len(self.memory.turns) == self.compared:
            return
        self.compared, mine = len(self.memory.turns), [row for row in self.memory.turns[-6:] if row["who"] == LOOPY and now - row["at"] < 60]
        for row in self.untold:
            if row["id"] in self.gave and any(shares(row["about"], turn["text"]) >= TOLD or shares(row["text"], turn["text"]) >= TOLD for turn in mine):
                row["told"] = self.wall()
                self.counts["told"] += 1
                self._later(self._write(reading.learn, row["id"], told=row["told"]))

    # Wondering.

    def _wonders(self, now, facts, *_):
        if not facts.engaged or self.thoughts >= THINKS or facts.awake_s < THINKS_S or facts.low or self.library.shut:
            return
        talks = now - self.thought_at > THINKS_APART_S and len(self._talk(self.heard)) >= NEW
        if not talks and (self.alone or facts.silent_s < ALONE_S or self.open) or now < rests_until([(row["at"], row["who"], row["text"]) for row in self.memory.turns]):
            return
        if self._begin(self._wonder(self._talk(max(0, len(self.memory.turns) - LOOKS)) if talks else [])):
            self.thought_at, self.thoughts, self.alone = now if talks else self.thought_at, self.thoughts + 1, self.alone or not talks
            self.heard = len(self.memory.turns) if talks else self.heard

    async def _wonder(self, talk):
        """From a talk, or out of nowhere, to what is worth asking and what is worth finding out."""
        era, names = self._seen(), Names(self.names())
        rows = [(row["who"], row["text"]) for row in talk]
        private = self.names()
        found = (await think(self.library.muse, rows, names=names, room=self.room(), likes=self._likes(), before=[*(row["question"] for row in self.before), *self.thought], of=[row["ident"] for row in talk[-30:]]))[:ASKS_BACK]
        for w in found:
            w.plain = nameless(w.question, private)
        known = [await self.memory.knows(w.question) for w in found]
        good = await second_look(self.library.fill, found, known, rows, names)
        if self._seen() != era:
            return
        self.thought += [w.plain for w in found]
        self.counts["wondered"] += len(found)
        self.counts["dropped"] += len(found) - len(good)
        LOG.info("She has wondered about %d things, and %d of them are worth it", len(found), len(good))
        self.open = [*[w for w in good if w.way == PEOPLE], *self.open][:4]
        for w in good:
            if w.way == WORLD and self.finds < FINDS and not self.library.shut:
                self.finds += 1
                piece = await self.library.find_out(w.question, w.search)
                if self._seen() != era:
                    return
                await self._remember(w, "found" if piece else "nobody knew")
                if piece is not None:
                    self.counts["found"] += 1
                    [row] = await self._shelve([dict(piece, title=w.question, wondered=w.question)])
                    self.found.add(row["id"])
                    await self._take_in(row)

    async def _remember(self, wonder, state):
        row = dict(id=f"w-{self.wall():.3f}", question=wonder.plain, way=wonder.way, state=state, at=self.wall(), new=True)
        self.before = [*self.before, row][-ASKED:]
        await self._write(_note, {k: v for k, v in row.items() if k != "new"})

    # Reading.

    async def _shelve(self, pieces):
        rows = await self._write(reading.add, pieces)
        if rows is None:
            rows = [dict(row, id=f"r-x{next(self.serial)}", brought=self.wall(), read=0., told=0., stays=None) for row in pieces]
        self.rows += rows
        return rows

    serial = itertools.count(1)

    def _brings(self, now, facts, *_):
        """Something new to read, once a day, if there isn't enough."""
        if facts.awake_s > BRINGS_S and len(self.unread) < STOCK - 1 and not self._today(self.brought) and now - self.tried_at > AGAIN_S and not self.library.shut and self._begin(self._bring()):
            self.tried_at = now

    async def _bring(self):
        had = {x for row in self.rows for x in (row.get("title"), row["link"])}
        pieces = await self.library.fetch(self._likes(), had, much=STOCK - len(self.unread))
        if pieces:
            self.brought = self.wall()
            await self._shelve(pieces)
        LOG.info("Her helper has brought her %d things to read", len(pieces))

    def _may_read(self):
        return bool(self.unread) and sum(self._today(row["read"]) for row in self.rows if row["read"]) < DAILY and not self.library.shut

    def _reads(self, now, facts, _, dreams):
        """In a daydream, and nobody can see what it is about. Or when it has been quiet for long though somebody looks at her, which lets her have none."""
        if facts.silent_s > (QUIET_S if dreams else IDLE_S) and not facts.taken and now - self.read_at > READS_APART_S and self._may_read() and self._begin(self._take_in(self.unread[0])):
            self.read_at = now

    async def _take_in(self, row):
        felt = (await reading.take_in(self.library.muse, row, self._likes(), self.rng))["felt"]
        row.update(felt=felt, read=self.wall())
        self.counts["read"] += 1
        await self._write(reading.learn, row["id"], felt=felt, read=row["read"])
        LOG.info("She has read something%s", "" if row.get("wondered") else f" from {row['source']}")  # where an answer stands may tell what the talk was about

    async def _before_sleep(self):
        """The last thing of a day. Tomorrow it's what she read before she fell asleep."""
        if self._may_read() and not any(self._today(row["read"]) for row in self.rows if row["read"]):
            await self._take_in(self.unread[0])

    # Coming out with it.

    def _opens(self, now, facts, *_):
        if not self.speaks_up or self.asked is not None or self.opens >= OPENS or facts.awake_s < FIRST_S or now - self.opened_at < APART_S:
            return
        turns = self.memory.turns
        talk = [(row["at"], row["who"], row["text"]) for row in turns]
        early = facts._replace(silent_s=facts.silent_s + EARLY_S * (self.decider is not None))  # so that the model has answered when the pause is long enough
        if why_not(early, talk, now) or self.memory.secret[0] + APART_S > now or any(row["who"] != LOOPY and now - row["at"] < APART_S and CONFIDED.search(row["text"]) for row in turns[-30:]):
            return
        kind, what = self._something(facts)
        if kind is None or not self._agrees(now, facts, [(row["at"], row["who"], row["text"]) for row in self._talk(max(0, len(turns) - LOOKS))]) or facts.silent_s < PAUSE_S:
            return
        if kind == "ask":
            who = what.whom or ("they" if len(facts.here) > 1 else next(iter(facts.here)))
            content = dict(kind="your_own_question", now=ASK.format(who=who, question=what.question))
        else:
            content = dict(kind="something_you_read", now=TELL.format(about=what["about"], source=what["source"]))
        if not self.tell(content, True):
            return
        self.opened_at, self.opens = now, self.opens + 1
        LOG.info("A pause is hers: she may %s", "ask something" if kind == "ask" else "tell of something")
        if kind == "ask":
            self.open.remove(what)
            self.asked = Asked(what, now, len(turns))
        else:
            self.tells += 1

    def _something(self, facts):
        today = sum(self._today(row["at"]) for row in self.before if row["way"] == PEOPLE and row["state"] != "nobody knew")
        told = {row["ident"] for row in self.memory.turns if row["secret"]}  # which may only have been said after she had begun to wonder
        self.open = [w for w in self.open if not told & {*w.of}]
        lost = any(row["state"] == "left" and self._today(row["at"]) for row in self.before)
        if not lost and today < A_DAY:
            for w in sorted(self.open, key=lambda w: -w.much):
                if not w.whom or w.whom in facts.here:
                    return "ask", w
        if self.tells < TELLS and (row := next((row for row in self.untold if row["id"] in self.gave), None)) is not None:
            return "tell", row
        return None, None

    def _agrees(self, now, facts, talk):
        """Whether the decision model takes it for a pause as well, if it may read along. If it doesn't answer, the rules have to do."""
        if self.decider is None:
            return True
        for key, _, answers, _ in self.decider.answers():
            self.looked = key, all(answers[name]["noul"] >= .5 for name in OPEN)
        began = round(now - facts.silent_s)
        if self.looked is not None and abs(self.looked[0] - began) > 2:
            self.looked = None
        if self.looked is None:
            names = Names(self.names())
            rows = [dict(who="Loopy" if who == LOOPY else "somebody", said=names.out(text)[:200]) for _, who, text in talk[-8:]]
            self.decider.ask(began, "", dict(talk=rows, silent_for_s=round(facts.silent_s), people=len(facts.here)), OPEN)
            self.looked = began, None
        return self.looked[1] if self.looked[1] is not None else facts.silent_s > PAUSE_S + WAITS_S

    # What comes back.

    def _answers(self, now, facts, *_):
        if self.asked is None:
            return
        wonder, at, n = self.asked
        turns = self.memory.turns[n:]
        put = next((k for k, row in enumerate(turns) if row["who"] == LOOPY and (asks(row["text"]) or "?" in row["text"])), None)
        if put is None:
            if now - at > BEGINS_S and facts.silent_s > 2.:  # she has kept it to herself, and may come to it another time
                self.asked = None
                self.open.append(wonder)
            return
        if not any(row["question"] == wonder.plain for row in self.before):
            self.counts["asked"] += 1
            self._later(self._remember(wonder, "asked"))
        said = [row for row in turns[put + 1:] if row["who"] != LOOPY and not self.aside(row["ident"]) and bare(row["text"])]
        if said and (facts.silent_s > THINKS_IT_OVER_S or len(said) > 3 or now - at > ANSWERS_S):
            self.asked = None
            if bare(" ".join(row["text"] for row in said)) in NOT_NOW:
                return self._later(self._became(wonder, "left"))
            self.counts["answered"] += 1
            self._later(self._keep_answer(wonder, turns[put], said))
        elif not said and now - turns[put]["at"] > ANSWERS_S:
            self.asked = None
            self._later(self._became(wonder, "left"))  # nobody took it up, so she is done with asking for today

    def _later(self, work):
        async def run():
            try:
                await work
            except Exception as wrong:
                self._trouble(work.__name__, wrong)
        task = asyncio.ensure_future(run())
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def _became(self, wonder, state):
        for row in [row for row in self.before if row["question"] == wonder.plain]:
            row["state"] = state
            await self._write(_note, {k: v for k, v in row.items() if k != "new"})

    async def _keep_answer(self, wonder, question, said):
        """A moment of hers. What was said is in the talk, and her night makes a memory of the two, checked as every other is."""
        ahead = self.wall() - self.clock()
        await self._became(wonder, "answered")
        here = said[0]["here"]
        moment = Moment(began=question["at"] + ahead, ended=said[-1]["at"] + ahead, who=tuple(here), strangers=any(r["strangers"] for r in said), hear=tuple(here) if any(r["secret"] for r in said) else ANYONE,
                        because=f"She had been wondering about something by herself, and asked: “{wonder.question}” What was said right after that is the answer, and she wants to know it for good")
        if (kept := await self._write(lambda shelf: Moments(shelf).add(moment))) is not None:
            self.moments[kept.id] = {question["ident"], *(row["ident"] for row in said)}

    def status(self):
        """Counts for the operator. No word of what it was about."""
        return dict(self.counts, open=len(self.open), unread=len(self.unread), usd=round(self.library.purse.spent, 4), wrong=sorted(self.wrong))


def _note(shelf, row):
    with shelf.change("wonders") as rows:
        rows[:] = [*(r for r in rows if r["id"] != row["id"]), row][-ASKED:]


def _drop(shelf, idents):
    with shelf.change("wonders") as rows:
        rows[:] = [row for row in rows if row["id"] not in idents]


# How it hangs together with the rest.


def look(host, policy, now):
    """What there is to know just now, for ``Curious.facts``."""
    from loopy.runtime.chest import on_a_call
    from loopy.runtime.runtime import State

    snap, provider, mind, memory = host.runtime.snapshot, host.provider, getattr(policy, "judging", None), host.memory
    talks = snap.state == State.ENGAGED and provider is not None and getattr(provider, "ready", False)
    awake = snap.state in (State.OPENING, State.ENGAGED)
    if not talks or mind is None:
        return Facts(), None, False, awake
    pastime, room, tune, album = mind.pastime, memory.room(now), mind.scene.tune, getattr(host, "album", None)
    voiced = max(provider._last_sent_voice, provider._last_remote_voice, provider._started_at or 0.)
    left = pastime.left_at
    pending = getattr(provider, "_ponders", False) or any(r.pending or not (r.finished or r.called) for r in provider.functions.requests.values())
    facts = Facts(True, now - voiced if provider.silent else 0., now - mind.began, frozenset(room.names), room.strangers, left is not None and now - mind.began - left > AWAY_S, on_a_call(mind, now), mind.downcast,
                  bool(mind.carried) or host.live_body_context(now).get("body") == "still requested", tune is not None and tune["quiet"] is None,
                  pending or provider._busy(now) or getattr(getattr(host, "chest", None), "game", None) is not None or getattr(album, "work", None) is not None and not album.work.done())
    voice = snap.scope.epoch, getattr(getattr(provider, "reminder", None), "compactions", 0)
    return facts, voice, pastime.begun and pastime.kind in ("dream", "light"), awake


def wear(host, policy, key, how, *, known=lambda: (), usd=USD, decide_key=None):
    """Give her that. Returns what has to run for it, or None if there is no memory to ask first. ``decide_key``: only where the decision model reads the talk anyway."""
    from loopy.curious.library import Library, papers_of
    from loopy.providers.decide import DecideClient, Decider
    from loopy.providers.outside import household
    from loopy.runtime.runtime import State

    if host.memory is None or host.talk is None:
        LOG.warning("She isn't curious in this run, for she has no memory that could be asked first")
        return None
    serial = itertools.count(1)

    def tell(content, response):
        provider, runtime, now = host.provider, host.runtime, host.clock()
        if provider is None or not hasattr(provider, "enqueue_context"):
            return False
        epoch = runtime.snapshot.scope.epoch
        if response and not host.hers.free(now):
            return False
        taken = provider.enqueue_context(encode(dict(kind="response_opportunity", content=content)) if response else content, provenance=f"curious:{next(serial)}", response=response, expires_at=now + (3. if response else 20.),
                                         applicable=lambda: runtime.snapshot.scope.epoch == epoch and runtime.snapshot.state == State.ENGAGED and (not response or provider.silent and host.clock() - provider._last_sent_voice > OWN_S))
        if taken and response:
            host.hers.begins(now, "a question")
            if (will := getattr(provider, "will", None)) is not None:
                will.next = max(will.next or 0., now + 2 * BEGINS_S)  # and that one takes time to answer
        return taken

    def private():
        return household(getattr(host, "keepsake", None), host.talk, known(), places=True)

    def room():
        """What is there for everybody to see: nothing that she only knows from hearsay, nor what somebody has told her of in confidence."""
        told = " ".join(row["text"] for row in host.memory.turns if row["secret"])
        things = [t.name for t in host.keepsake.things if t.name and not t.told and not shares(t.name, told)] if getattr(host, "keepsake", None) is not None else []
        mind = getattr(policy, "judging", None)
        return list(dict.fromkeys([*things, *(t.what for t in (mind.pastime.things.values() if mind is not None else ()))]))[:8]
    decider = Decider(DecideClient(decide_key), context="Loopy is a small robot on a desk, a friend of the people there. This is the end of a talk with her, and then it became quiet.", usd=.01, apart=True, what="Her look at a pause") if decide_key else None
    # Only what it has cost today is written there, so that a second visit doesn't begin with a full purse
    library = Library(key, folder=host.memory.shelf.folder / "curious", limit=usd, private=private, papers=papers_of(host.memory.shelf.folder))
    host.curious = Curious(library, host.memory, lambda: look(host, policy, host.clock()), tell, asks=how == "on", names=lambda: private()[0], room=room, decider=decider, clock=host.clock,
                           aside=lambda ident: any(t.ident == ident and t.aside for t in host.talk.turns), revision=lambda: host.talk.revision)

    async def attend():
        try:
            await host.curious.attend()
        finally:
            await library.close()
    return attend
