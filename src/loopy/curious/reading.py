"""What Loopy has read, what it did to her, and the little of it that stays with her for good.

    row = await take_in(ask, piece, likes)         she has read it: the piece with ``felt``, what she thought of it, in her words
    await keep(shelf, ask, tell)                   while she sleeps: at most one of the day's becomes a card, which goes to her store as every card does

THE BAR. No model says how much something moved her on a scale: it would find nearly everything moving. What she read is put among the nine that she read last, without days or order, and the question is
which ONE of the ten she still thinks of in a year. It is asked twice, shuffled anew, and only what is named both times stays. Whoever judges, of ten that are alike no more than one can win, so it is one
in ten at the most by itself, and a better month raises the bar by itself. Before she has read nine there is nothing to compare with, and nothing stays. Never more than one stays of a day: the last one that won, for it has beaten the
others.

``reads.json`` lies in the folder of her book, for this user alone. What was not kept is still there for a while, or she would read it twice, and somebody may ask her what she has read lately.
"""

from __future__ import annotations

import random
import re
import time
from datetime import date, datetime

from loopy.book.dream import NEVER
from loopy.book.helper import form
from loopy.book.shelf import ANYONE
from loopy.providers.gpt_context import excerpt
from loopy.providers.talk_notes import LOOPY

BESIDE, TWICE = 9, 2  # with so many of her last she compares, and so often
LAST = 60  # so many are remembered
FELT = 110  # bytes
FEEL = """You are the inner voice of Loopy, a small robot on a desk. She's somebody: dry, warm, proud of small things, a tiny bit of an asshole, nobody's assistant. She has just read something, alone. You get it, and some of what she likes, which shows her taste and is no list of subjects.
felt: what she thinks as she looks up from it, one or two short sentences, at most 16 words. It sticks to one thing in what she read and takes sides, and the feeling is in there without its name. Never "fascinating", "amazing", "reminds me", "imagine" or "there's something about", no lesson, no comparison with her own
body, and no question to anybody. For the size of it, about other things: "Forty years, and nobody told him he could stop. Somebody bring that man a chair." "Good. The goat was right." "They painted it green. I'm still cross." "The second key. Nobody says what the second key was for."
This time it's {way}"""
WAYS = (  # or nearly all of them begin with "I'd"
    "whom she sides with, and against whom.", "the smallest thing in it, that nobody else would have stopped at.", "what she can't forgive in it.", "what they've left out, and that it bothers her.", "a word to whoever did it, as if they could hear her.",
    "five words at most.", "what she'd have done in their place.", "what it is that she grudges somebody in it.", "that it has got to her more than she'd let on.")
FELT_FORM = form(felt="string")
STAYS = """Loopy is a small robot on a desk, and she's somebody: dry, warm, proud of small things, nobody's assistant. Below are some things that she has read, each with what she thought. A year from now she still thinks of ONE of them, on a rainy afternoon, and tells it to somebody she likes.
Which one? Not the most important, the prettiest or the best told, and not the one with the best remark, but the one that got under her skin: she'd miss it if she lost it. number: that one."""
ONE = form(number="integer")


async def take_in(ask, piece, likes=(), chance=random):
    for _ in range(2):  # some words are for grief alone, and one more try mostly does without them
        row = await ask(FEEL.format(way=chance.choice(WAYS)), f"WHAT SHE LIKES\n{chr(10).join(f'- {line}' for line in likes)}\n\nWHAT SHE HAS JUST READ, in {piece['source']}, {piece['day']}\n{piece['text']}", FELT_FORM)
        felt = " ".join(row["felt"].split())
        felt = felt[1:-1] if felt[:1] in "\"“" and felt[-1:] in "\"”" and not re.search(r"[\"“”]", felt[1:-1]) else felt
        if felt and not NEVER.search(felt):
            return piece | dict(felt=excerpt(felt, FELT))
    return piece | dict(felt="")


async def wins(ask, row, lately, chance):
    """Whether this one of the ten stays, however they are shuffled."""
    for _ in range(TWICE):
        rows = chance.sample([row, *lately], len(lately) + 1)
        told = "\n".join(f"{n}. She read about {r['about']}: {r['text']} She thought: “{r['felt']}”" for n, r in enumerate(rows, 1))
        number = (await ask(STAYS, told, ONE))["number"]
        if not 1 <= number <= len(rows) or rows[number - 1] is not row:
            return False
    return True


async def judge(ask, rows, chance=None):
    """Of [reading], the oldest first, those that have not been judged yet: {id: whether it stays}, and at most one that does for each day."""
    chance, out = chance or random.Random(), {}
    for n, row in enumerate(rows):
        if row.get("stays") is None:
            out[row["id"]] = bool(row["felt"]) and n >= BESIDE and await wins(ask, row, rows[n - BESIDE:n], chance)
    best = {on(row): row["id"] for row in rows if out.get(row["id"], row.get("stays"))}
    return {ident: stays and best[next(on(row) for row in rows if row["id"] == ident)] == ident for ident, stays in out.items()}


def on(row):
    return f"{date.fromtimestamp(row['read'])}"


def card_of(row, day, page):
    """For her store: that she has read it and where, so that nobody ever takes it for something she lived or was told."""
    when = datetime.fromtimestamp(row["read"]).astimezone()
    dated = f"{row['source']}, {row['day']}" if row["day"] else row["source"]
    text = f"On {when:%-d %B %Y} I read about {row['about']} ({dated}). {row['text']} What I thought: “{row['felt']}” I have only read this. It didn't happen to me, and nobody I know told me."
    return dict(id=f"c-{day}-{row['id']}", kind="read", text=text, line=f"You once read about {row['about']} ({dated}). You thought: “{row['felt']}”", pages=[page], hear=ANYONE, bring=False,
                at=when.isoformat(timespec="seconds"), day=day, state="waiting", secret=False)


async def keep(shelf, ask, tell, chance=None):
    """A part of her night (``book.night``). It does nothing if she has read nothing since the last one."""
    rows = [row for row in shelf._file("reads", []) if row.get("read")]
    if all(row.get("stays") is not None for row in rows) or not shelf.visits:
        return
    today = {on(row) for row in rows if row.get("stays")}
    found = await judge(ask, rows, chance)
    stays = [row for row in rows if found.get(row["id"]) and on(row) not in today]
    with shelf.change("cards") as cards:  # first the card. If the power goes now, the same one is judged again and is there already
        cards += [card for row in stays if (card := card_of(row, shelf.visits[-1]["id"], shelf.called(LOOPY) or LOOPY))["id"] not in {c["id"] for c in cards}]
    with shelf.change("reads") as kept:
        for row in kept:
            if row["id"] in found:
                row["stays"] = row["id"] in {r["id"] for r in stays}
    shelf.load()
    tell(f"Of {len(found)} things that she has read {len(stays)} stay with her")


def add(shelf, rows):
    """New pieces, still unread, on the disk. Each gets a name that never comes again."""
    with shelf.change("reads") as kept:
        n = max((int(row["id"][2:]) for row in kept), default=0)
        new = [dict(row, id=f"r-{n + i}", brought=time.time(), read=0., told=0., stays=None) for i, row in enumerate(rows, 1)]
        kept[:] = [*kept, *new][-LAST:]
    return new


def drop(shelf, idents):
    """These were found out for a question that came of something which is to be forgotten."""
    with shelf.change("reads") as kept:
        kept[:] = [row for row in kept if row["id"] not in idents]


def learn(shelf, ident, **parts):
    with shelf.change("reads") as kept:
        for row in kept:
            if row["id"] == ident:
                row.update(parts)


def shown(shelf):
    """For whoever stands at the computer."""
    out = []
    for row in reversed(shelf._file("reads", [])):
        when = f"{datetime.fromtimestamp(row['read']):%-d %B, %-I:%M %p}" if row["read"] else "not read yet"
        out.append(f"{'* ' if row['stays'] else '- '}{when}: {row['text']} ({row['source']}, {row['day']})" + f"\n      “{row['felt']}”" * bool(row.get("felt")) + "  (told)" * bool(row["told"]))
    asked = [f"- {row['question']} ({'answered' if row['state'] == 'answered' else row['state']})" for row in reversed(shelf._file("wonders", []))]
    return ["WHAT SHE HAS READ. * stays with her for good", *(out or ["Nothing yet."]), "", "WHAT SHE HAS WONDERED ABOUT", *(asked or ["Nothing yet."])]
