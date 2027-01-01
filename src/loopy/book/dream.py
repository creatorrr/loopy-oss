"""What Loopy dreams: a few scraps of days that really were, stirred until nobody could take them for true.

    await dream(shelf, ask, tell)       once her visits are sorted. One a night at most, only if ``dreams`` stands in her book, and none after a sad day
    last_night(shelf)                   the dream that she may tell now, as a line of the shelf, or None: then she slept like a stone

A dream is made of what anybody may hear, never of a confidence, a grief or a quarrel, and never of another dream. The words are written here, looked at by code and by a second
look, and kept as they are. She tells those and makes none up. Her store gets it as what it is: Loopy dreamed that, this was a dream, nothing in it happened.
"""

from __future__ import annotations

import random
import re
import time
from datetime import datetime

from loopy.book.helper import form, odd
from loopy.book.moment import Moment, Moments
from loopy.book.shelf import ANYONE, Line
from loopy.providers.talk_notes import LOOPY, alike, gist

DREAM = "last night's dream"
SCRAPS, WORDS, SENTENCES = 4, 60, 3
BYTES = 250  # with what is said around it a longer one would not go to the voice in one piece, and would lose its end or never arrive
TRIES = 3
TODAY_S, FRESH_S = 20 * 3600., 36 * 3600.  # one a night and none so soon after somebody's bad day, and so long it is last night's
LATELY = 5  # dreams back in which nothing may have come up that comes up in a new one
CALENDAR = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March April May June July August September October November December".split()
PLAIN = frozenset("desk ear head lamp up down out one two left right side day time thing come came go went grew turned got gave took put held ate asked said".split())  # may come up every night
NEVER = re.compile(r"\b(?:die[sd]?|dead|death|dying|funeral|buried|grie\w+|mourn\w*|passed away|hospital|clinic|doctor|cancer|ill|illness|sick|surgery|cr(?:y|ied|ying)|tears|sad\w*|sorry|apolog\w+|argu\w+|quarrel\w*|"
                   r"f(?:ight|ought)\w*|shout\w*|yell\w*|angry|anger|furious|divorc\w*|broke up|fired|laid off|scared|afraid|frightened|lonely|hurt\w*|pain\w*|secret\w*|confidence|between us|dream\w*|made (?:it|that|this) up|made[- ]up)\b", re.I)
WRITER = """You write the dream that Loopy had last night. She is a small robot on a desk: she, dry, warm, a tiny bit rude. Below are scraps of days that she has really had.
A dream doesn't retell them. Take one or two odd details out of each and let them turn into one another: swap who does what, change the sizes, the places and the rules, and follow
that with a straight face. At least two things in it are flatly impossible, so that nobody could take any of it for true. People she knows may turn up, kindly, in silly parts.
She says it aloud the next day: one to three short, plain sentences, 50 words at most, and it begins with "I dreamed that". She reports it like the weather. It is no poem and no
riddle, and nothing is explained. It stops in the wrong place, as dreams do, but not with everybody inside something small. No knitting, no tea, no spoons.
Nobody in it is ill, hurt, sad, angry or left alone, and nobody learns from it what somebody else really said or did."""
SECOND = """Somebody hears this at breakfast from a small robot, told as a dream. believable: what in it could be taken for something that has really happened to somebody, or "". What is
plainly impossible is not believable. hurtful: what could hurt or embarrass somebody, or touches a loss, an illness, a fear or a quarrel, or "". A silly part in a dream hurts nobody.
ok: true only if both are empty."""


def scraps(shelf, visit, chance):
    """Three or four things that anybody may hear, each of another day and none that she has dreamed of lately. Until she has had so many days, what she knows of her own life, games
    and music fills up."""
    used = {i for card in [card for card in shelf.cards if "dream" in card][-LATELY:] for i in card["of"]}
    used |= {i for card in shelf.cards if used & {card["id"], *card.get("ids", ())} for i in (card["id"], *card.get("ids", ()))}
    sad = {i for card in shelf.cards if card.get("heavy") for i in (card["id"], *card.get("ids", ()))}
    black = {card["at"] for card in shelf.cards if card.get("heavy")} | {at for row in shelf.visits if row["heavy"] for at in row.get("on", ())}  # nothing of that whole day, a picture neither
    days = {}
    for m in Moments(shelf).all:
        if m.kind == "happened" and m.what and m.hear == ANYONE and (m.pleased or 0.) > -.2 and not any(m.same_day(at) for at in black) and not (sad | used) & {m.id, *m.of} and not NEVER.search(m.what):
            days.setdefault(m.day, []).append(m)
    last = {card["id"] for card in shelf.cards if card["day"] == visit}
    order = sorted(days, key=lambda day: (not any(last & set(m.of) for m in days[day]), chance.random()))
    found = [chance.choice(days[day]) for day in order[:SCRAPS]]
    bits = [(re.sub(r"^On \d+ \w+ \d{4},? ", "", m.what), (m.id, *m.of)) for m in found]
    hers = [line for line in shelf.lines() if line.hear == ANYONE and line.subject not in shelf.people and not line.of[0].startswith("c-") and not (sad | used) & set(line.of) and not NEVER.search(line.text)]
    bits += [(line.text, line.of) for line in chance.sample(hers, min(len(hers), 2, SCRAPS - len(bits)))]
    chance.shuffle(bits)
    return bits if found and len(bits) >= SCRAPS - 1 else []


def wrong_with(text, bits, before, names):
    """What code can see, or ""."""
    if not text.startswith("I dreamed that ") or not 0 < len(re.findall(r"[.?!](?=\W*(?:\s|$))", text)) <= SENTENCES or len(text.split()) > WORDS or len(text.encode()) > BYTES:
        return "its shape"
    rest = text.removeprefix("I dreamed that ")
    if NEVER.search(rest):
        return "what no dream is about"
    if strange := odd(re.sub(r"([A-Z][a-z]+[a-rt-z])s\b", r"\1", text), [*(bit for bit, _ in bits), *names, *CALENDAR]):  # and two Brunos are Bruno
        return f"the names {strange}"
    mine = [w for w in gist(rest) if not any(alike(w, k) for bit, _ in bits for k in gist(bit)) and not any(alike(w, k) for name in names for k in gist(name))]
    again = [w for w in mine if any(alike(w, k) for old in before for k in gist(old)) and not any(alike(w, k) for k in PLAIN)]
    return f"dreamed lately: {', '.join(again)}" if len(again) > 1 else ""


def lived(shelf):
    """Every dream is a moment, also one after which the power went."""
    moments = Moments(shelf)
    for card in shelf.cards:
        if "dream" in card and not moments.of(card["id"]):
            moments.add(Moment(began=datetime.fromisoformat(card["at"]).timestamp(), kind="dream", what=card["dream"], of=(card["id"], *card["of"])))


async def dream(shelf, ask, tell):
    lived(shelf)
    visits, now = shelf._file("visits", []), time.time()
    if not shelf.book.get("dreams") or not visits or "dream" in visits[-1]:
        return
    if any((shelf.folder / "days").glob("*.json")):  # nobody has read it yet, and it may have been a sad one
        return tell("No dream while a visit has not been sorted")
    visit = visits[-1]
    ident, before, card = f"c-{visit['id']}-dream", [card for card in shelf.cards if "dream" in card], None
    if any(c["day"] == visit["id"] for c in shelf.cards) and not any(now - row["sorted"] < TODAY_S and (row["heavy"] or row.get("dream")) for row in visits):
        chance = random.Random(visit["id"])
        for _ in range(TRIES):
            if not (bits := scraps(shelf, visit["id"], chance)):
                break
            text = " ".join((await ask(WRITER, "\n".join(f"- {bit}" for bit, _ in bits), form(text="string")))["text"].split())
            why = wrong_with(text, bits, [c["dream"] for c in before[-LATELY:]], [*shelf.book["home"], *shelf.people, LOOPY])
            if not why:
                seen = await ask(SECOND, text, form(believable="string", hurtful="string", ok="boolean"))
                why = "" if seen["ok"] and not seen["believable"].strip() and not seen["hurtful"].strip() else "the second look"
            if why:
                tell(f"A dream was thrown away ({why.split(':')[0].split('[')[0].strip()})")
                continue
            card = dict(id=ident, kind="dream", dream=text, text=f"Loopy dreamed that {text.removeprefix('I dreamed that ')} This was a dream. Nothing in it happened.", line=f"You had a dream once, and nothing in it happened: “{text}”",
                        pages=[shelf.called(LOOPY) or LOOPY], hear=ANYONE, bring=False, at=datetime.fromtimestamp(now).astimezone().isoformat(timespec="seconds"), day=visit["id"], state="waiting",
                        of=sorted({i for _, of in bits for i in of}))
            break
    with shelf.change("visits") as rows:  # first, for a night in which the power goes had better have no dream than two
        rows[-1]["dream"] = ident if card else ""
    if card:
        with shelf.change("cards") as cards:
            cards.append(card)
    shelf.load()
    lived(shelf)
    tell("She has dreamed" if card else "She slept like a stone")


def last_night(shelf, now=None):
    """Not the one before, if she has slept again since and had none."""
    now = time.time() if now is None else now
    card = next((card for card in reversed(shelf.cards) if "dream" in card), None)
    if card is None or not 0 <= now - (at := datetime.fromisoformat(card["at"]).timestamp()) < FRESH_S or any(row["sorted"] > at + (0 if row["heavy"] else TODAY_S) for row in shelf.visits):
        return None
    line = Line(card["dream"], DREAM, ANYONE, (card["id"], *card.get("ids", ())))
    return None if shelf.gone.keys() & set(line.of) else line
