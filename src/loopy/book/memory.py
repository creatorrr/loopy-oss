"""Loopy's memory while she is awake: what comes to mind when she sees somebody, what comes back when she is asked, and what is let go.

    memory.saw(now, names)             whose faces are in the newest picture: a name, "" for nobody knows, None for somebody who is not in the gallery
    memory.hears(now, ...)             a turn of the talk is over. Returns the turns that must not be told again after a sleep
    memory.brief(now, told)            what the voice is to know of whoever is here, in quiet texts, each once
    await memory.run("think_back", dict(question="Who won last time?"))      what comes back, seconds later
    memory.forget("the lamp")          gone, and how to say so

The pages are read once, before she wakes, and lie in memory. Only ``think_back`` asks the store, beside the talk, and if nobody answers there the
pages have to do. Who is here is known from faces and voices, on this computer. What somebody only says of themselves is believed in a talk, and opens
no page.

What people say is kept for the night only with ``keeps``, on this computer, and is gone from here as soon as it has become cards (``night.py``).
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
import unicodedata
from collections import deque
from datetime import datetime

from loopy.book.dream import DREAM, last_night
from loopy.book.shelf import ANYONE, Line, Room
from loopy.book.store import Lost, Refused
from loopy.providers.gpt_context import APPEND_BYTES, excerpt
from loopy.providers.talk_notes import LOOPY, alike, gist, to_forget

LOG = logging.getLogger("loopy.memory")
KNOWN_S, GAP_S = 3., 5.  # somebody is known who has had their name for so long, without being out of view for longer than that
STAYS_S = 120.  # and whoever was seen or heard so lately may still be in the room, stranger or not, and is not to hear what is not for them
NEAR_S = 15.  # but only whoever was so lately has surely heard what was said, and may be told it again
DOUBT_S = 10.  # so long a face may be in doubt before it was somebody else's
ALONE_S = 20.  # so long only those are here who may hear it, before more comes to mind
RECALL_S = 11.  # the longest she thinks back
PLAIN = .9  # a page fits a question so well that nobody else has to be asked
FITS = .45  # and this well, when nobody else answers
LOOSE = .25  # so well at least before she is shown it and judges herself whether it is what they meant
MEANT = .6  # and this well, when somebody wants it forgotten
THAT_S = 120.  # "forget that" may mean what came to her mind so lately
AT_ONCE = 3  # memories that are let go because of one word. More, and she asks which
WRITES_S = 10.
SECRET_S = 45.  # what the same one says so shortly before and after "between us" is meant as well
MARK = "[YOUR MEMORY]"
KNOWS = MARK + " {name} is here. This is what you know from before today, and it's true. Act on it. Don't recite it and don't say that you remember."
BRING = MARK + " For {name}, one of these at most, once, and only when the talk gets near it. Not in a hello:"
NOT_THEM = MARK + " That isn't {name} after all. Let go of what came to your mind about {name}."
COMPANY = MARK + (" Somebody is here whom you don't know. What you know of {names} from before is not for them, so you leave it alone, also when you're asked. "
                  "Your games, songs, jokes and your own life are for everybody.")
ALSO = MARK + " {name} is here now. What is between you and {others} alone is not for {name}: not a word of it, no hint, and nothing about having one."
ALONE = "Between you and {name} alone: {text}"
FOUND = "What has come back to you. Tell the one thing they wanted, short, in new words, like somebody it has just come back to. No date unless they ask. If it only says that nobody knows, you haven't got it, and say that."
MAYBE = "This is all that has come back, and it may be about something else. Only if it answers them, tell that one thing, short, in new words. If not, you haven't got it, and you say so lightly and don't guess."
NOTHING = ("Nothing has come back that you could tell them, so you haven't got it. Say so lightly, in a few words of your own. Don't guess, don't fill it in, and don't say it never happened. "
           "If it's about somebody else, they can ask them.")
AWAY = "It won't come just now, which doesn't mean it never happened. Say so in a few words of your own, and don't guess. They can tell you."
GONE, ON_ITS_WAY = "Gone. Nothing of it is left with you.", "Forgotten here. The rest is on its way out. That's how you say it if they ask, and not that all of it is gone."
WHICH = "Too much hangs on that, so nothing is gone yet. Ask which one thing they mean."
LISTED = "Forgotten here. What is kept for good somebody at home has to let go of as well, and that's how you say it."
DREAMT = MARK + " You dreamed last night, and nothing in it happened. If somebody asks whether you did, tell it once, in these words, and add nothing to it: ‘{text}’{now_and_then}"
NOW_AND_THEN = " This once you may also come out with it by yourself, late, when nobody is sad or busy and the talk has a hole in it."
TOLD_IT = MARK + " You've told last night's dream already. Asked for it again, you say so lightly."
STONE = MARK + " You didn't dream last night. Asked whether you did, you slept like a stone, and you make no dream up."
ONE_IN = 3  # mornings on which it comes to her by herself
DREAMED = re.compile(r"\b(?:did|have|has) (?:i|you|she|loopy)(?: \w+)? dream|\bdream\w*(?: \w+){0,3} (?:last night|tonight|today|this morning|just now)\b|\blast night['’]?s dream|\bwhat (?:did|have) (?:i|you|she|loopy) dream", re.I)
WHOM = r"(?:any(?:one|body)(?: else)?|him|her|them|(?-i:[A-Z])\w+)"
CONFIDED = re.compile("|".join((  # what people say when it is for her alone. One time too many costs little: then it is for whoever said it, and gone after a nap
    r"(?<!difference )\bbetween (?:us|you and me|the two of us)\b",
    r"\b(?:don['’]?t|do not|never|not|can['’]?t|mustn['’]?t|won['’]?t|dare) (?:you )?(?:dare )?(?:ever )?(?:tell|(?:say|mention) (?:it|that|this|a word|anything) to) " + WHOM + r"\b",
    r"\b(?:don['’]?t|do not|never) (?:tell(?=\s*(?:[.,;!?]|$))|let " + WHOM + r" (?:know|find out)\b|repeat (?:it|that|this)\b|spoil it\b)|\bnot a word (?:to|about)\b|\bnot a word\W*$",
    r"\bhaven['’]?t told " + WHOM + r"\b|\b(?:mustn['’]?t|must not|shouldn['’]?t|needs? to) know\b|\b(?:doesn['’]?t|nobody|no one|they don['’]?t)(?: else)? knows?(?: (?:it|this|that|about (?:it|this|that)))?(?: yet\b|\s*[.,;!]|$)",
    r"\b(?:it['’]?s|it is|this is|that['’]?s|that is|tell you|hear|i have|i['’]ve got|keep) (?:a|our|my) (?:little |big )?secret\b|\bkeep (?:it|this|that) (?:a secret|secret|quiet|to yourself|between us)\b",
    r"\bin confidence\b|\bconfidential\b|\boff the record\b|\bfor your ears\b|\bstays in (?:this|the) room\b|\bleaves? (?:this|the) room\b|\bhear (?:it|that|this) from me\b|(?<!what )\ba surprise(?: for\b|\s*[.,;!]|$)",
    r"(?<!मुझे )(?<!मुझको )(?<!हमें )(?<!\w)(?:मत|ना) बता|(?<!\S)(?:को|से) (?:भी )?(?:मत|नहीं|ना|न) (?:बता|बोल|कह)|(?<!\S)किसी को (?:भी )?पता (?:नहीं|ना|न) चल|(?:हमारे|हम दोनों के) बीच|राज़|राज की बात|अपने तक (?:ही )?रख",
    r"\b(?!mujh|hum|tum|aap)\w+ ?(?:ko|se) (?:bhi )?(?:mat|nahi|nahin|na) (?:bata|bol|keh|kah)|\b(?:use|unhe|unhen) (?:mat|nahi|nahin|na) bata|\bkisi ko (?:bhi )?pata (?:nahi|nahin|na) chal"
    r"|\b(?:hamare|humare|(?:hum|ham) (?:dono|donon) ke) beech\b|\b(?:raaz|secret) (?:hai|ki baat|rakh)|\bapne tak (?:hi )?rakh")), re.I)


def confided(text):
    """Apply the same rule to a live caption, an invitation and the written book.

    A Hindi ज़ can also arrive as a single ज़ from a recogniser.
    """
    return CONFIDED.search(unicodedata.normalize("NFC", text)) is not None


def pieces(head, lines, most=APPEND_BYTES):
    """As few texts as hold these lines, because the voice takes so much at a time. Each says what it is."""
    texts = [head]
    for line in lines:
        line = "\n- " + excerpt(line, most - len(head.encode()) - 4)
        texts = [*texts[:-1], texts[-1] + line] if len((texts[-1] + line).encode()) <= most else [*texts, MARK + line]
    return texts


def shares(what, text):
    """How many of the words that say something are in the other text as well, from 0 to 1."""
    words, there = gist(what), gist(text)
    return sum(any(alike(w, k) for k in there) for w in words) / len(words) if words else 0.


class Recollection(dict):
    """Keep the evidence's access rules local. Only the ordinary answer goes on the wire."""

    def __init__(self, text, tell, lines, *, source=None):
        super().__init__(status="found", text=text, tell=tell)
        self.permissions = tuple(line.hear if line.hear == ANYONE else tuple(line.hear) for line in lines)
        self.source = source  # an index into last, never part of the tool response


class Memory:
    """One for the whole of Play, on the host's loop. ``store`` opens a connection to her store on an earlier thread, or is None, and ``strange`` says whether a voice was just heard that is nobody's."""

    def __init__(self, shelf, store=None, *, keeps=False, strange=lambda: False, clock=time.monotonic):
        self.shelf, self.store, self.keeps, self.strange, self.clock = shelf, store, keeps, strange, clock
        self.withheld_for_visit = False
        self.era = 0  # grows when something is forgotten, so that nothing on its way comes any more
        self.faces, self.voices = {}, {}  # {name: (since when, until when)}, and {name: when last heard}
        self.doubts = {}  # {name: since when the gallery is not sure of them any more}
        self.beside_at = self.empty_at = -math.inf  # when a face without a name was last beside one that has one, and when nobody was in view
        self.nobody, self.stranger_at = 0, -math.inf  # looks in a row with a face that is not in the gallery, and when such a one was last here
        self.came, self.listening = -math.inf, Room()  # since when it is the same people who listen
        self.offered = {}  # what she may bring up, until she does
        self.last = deque(maxlen=8)  # (when, line) of what came to her mind lately
        self.turns, self.secret = [], (-math.inf, "")  # the talk of this visit, and until when somebody speaks in confidence
        self.day, self.changed, self.todo = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S"), False, deque()
        self.again = []  # what could not be written so far
        self.talks = None  # a ``history.talks.Talks``, what was said on other days word for word, with ``--history on``
        self.counts = dict(briefs=0, asked=0, found=0, forgotten=0, faults=0)

    # Who is here.

    def saw(self, now, names, denied=()):
        """``denied`` are names whose owners say that this is not them."""
        for name in [n for n in self.faces if n.casefold() in denied]:
            self.mistaken(name)
        self.nobody = self.nobody + 1 if None in names else 0
        self.empty_at = self.empty_at if names else now
        self.beside_at = now if "" in names and any(names) else self.beside_at
        if self.nobody > 1:
            self.stranger_at = now
        for name in filter(None, names):
            self.doubts.pop(name, None)
            since, until = self.faces.get(name, (now, -math.inf))
            self.faces[name] = now if now - until > GAP_S else since, now
        return names

    def doubt(self, now, name):
        """The face may be somebody else's. Most often it was only a head that moved, and is known again soon. Until then nothing is told that is theirs."""
        self.doubts.setdefault(name, now)

    def mistaken(self, name):
        """That was not them."""
        for kept in (self.faces, self.voices, self.doubts):
            kept.pop(name, None)

    def room(self, now):
        if self.strange():
            self.stranger_at = now
        for name in [n for n, at in self.doubts.items() if now - at > DOUBT_S]:
            self.mistaken(name)
        room = Room(frozenset(n for n, (_, until) in self.faces.items() if now - until < STAYS_S) | {n for n, at in self.voices.items() if now - at < STAYS_S}, now - self.stranger_at < STAYS_S or bool(self.doubts), self._face(now))
        if (room.names, room.strangers) != (self.listening.names, self.listening.strangers):
            self.came = now
        self.listening = room
        return room

    def _face(self, now):
        """Whether somebody who is known has been in view just now, and nobody whom she can't name beside them or after them. A voice is not enough for a confidence,
        because now and then a stranger's sounds like one that she knows. And whoever comes in when Ada has gone is not Ada because she was here a minute ago."""
        return any(now - until < NEAR_S and until > self.empty_at for _, until in self.faces.values()) and now - self.beside_at > NEAR_S

    def told(self, line):
        """A line as she gets it. That something is for one person alone she could not know from its words."""
        return ALONE.format(name=line.hear[0], text=line.text) if line.hear != ANYONE and len(line.hear) == 1 < len(self.shelf.book["home"]) else line.text

    def known(self, now):
        """Whoever has been here for some seconds, by their face or by their voice, the one who came first in front."""
        seen = {n: since for n, (since, until) in self.faces.items() if now - until < GAP_S and until - since >= KNOWN_S}
        return sorted({n: at for n, at in self.voices.items() if now - at < GAP_S} | seen, key=lambda n: self.faces.get(n, (now,))[0])

    # What comes to mind.

    def brief(self, now, told, *, public_only=False, present=None):
        """New texts for a voice that has been ``told`` {name: the lines so far}. Nothing twice, and nothing that somebody here may not hear."""
        if self.withheld_for_visit:
            return []
        room, texts = self.room(now), []
        for name in [name for name in told if name not in ("", DREAM) and name not in self.faces and name not in self.voices]:
            del told[name]
            texts.append(NOT_THEM.format(name=name))
        for name in self.known(now):
            if present is not None and name not in present:
                continue
            if name in told and now - self.came < ALONE_S:
                continue
            fresh = [line for line in self.shelf.read(name, room)
                     if (not public_only or line.hear == ANYONE) and line.text not in told.get(name, ())
                     and not (line.bring and self.shelf.used(line))]
            if fresh:
                texts += pieces(KNOWS.format(name=name), [self.told(line) for line in fresh if not line.bring])
                if bring := [line for line in fresh if line.bring][:2]:
                    texts += pieces(BRING.format(name=name), [self.told(line) for line in bring])
                    self.offered |= {line.text: line for line in bring}
                self.counts["briefs"] += 1
                LOG.info("%s lines about somebody who is here came to her mind, %s of them to bring up", len(fresh), len(bring))
            told.setdefault(name, set()).update(line.text for line in fresh)
            others = [n for n, lines in told.items() if n not in ("", name) and any(line.hear != ANYONE and name not in line.hear and line.text in lines for line in self.shelf.lines(self.shelf.called(n)))]
            if others and ALSO not in told[name]:
                told[name].add(ALSO)
                texts.append(ALSO.format(name=name, others=" and ".join(others)))
        if not public_only and self.shelf.book.get("dreams") and any(name in told for name in self.known(now)) and TOLD_IT not in told.get(DREAM, ()):
            if DREAM not in told or (dream := last_night(self.shelf)) and self.shelf.used(dream):
                texts.append(self.dreamt())
                told.setdefault(DREAM, set()).add(texts[-1])
        if now - self.stranger_at >= STAYS_S:  # a face in doubt is no reason to speak of company
            told.pop("", None)
        elif "" not in told:
            theirs = [name for name, lines in told.items() if any(line.hear != ANYONE and line.text in lines for line in self.shelf.lines(self.shelf.called(name)))]
            texts += [COMPANY.format(names=" and ".join(theirs))] if theirs else []
            told |= {"": set()} if theirs else {}
        return texts

    def dreamt(self):
        """Last night's dream for the voice, in its own words, or that there was none. Now and then she may begin with it, on a later day than the one it was dreamed on."""
        line = last_night(self.shelf)
        if line is None:
            return STONE
        if self.shelf.used(line):
            return TOLD_IT
        self.offered[line.text] = line
        day = next(card["at"][:10] for card in self.shelf.cards if card["id"] == line.of[0])
        mine = day != f"{datetime.fromtimestamp(time.time()):%Y-%m-%d}" and sum(map(ord, line.text)) % ONE_IN == 0
        note = DREAMT.format(text=line.text, now_and_then=NOW_AND_THEN * mine)
        return note if len(note.encode()) <= APPEND_BYTES else DREAMT.format(text=line.text, now_and_then="")  # a longer note would never reach her

    def _her_dream(self, question):
        """Whether it is about what she has dreamed last night, and not about a dream that Ada has told her. The dreamer is the one who stands next to that word."""
        if not self.shelf.book.get("dreams") or not DREAMED.search(question) or re.search(r"\b(?:so far|ever|all|before)\b", question):
            return False
        words = [re.sub(r"['’]s$", "", w) for w in re.findall(r"[\w'’]+", question)]
        n, home = next(n for n, w in enumerate(words) if "dream" in w.casefold()), {name.casefold() for name in self.names()}
        for at in (*range(n - 1, -1, -1), *range(n + 1, len(words))):
            if (word := words[at]).casefold() in ("i", "you", "my", "your", "loopy"):
                return True
            if word.casefold() in home | {"he", "she", "they", "his", "her", "their"} or at and word[0].isupper():
                return False
        return True

    def _just_read(self, source, room):
        """Recheck the most recent store result for the same person, without keeping another copy."""
        if not source or not self.last or room.strangers or len(room.names) != 1 or not room.face:
            return
        at, line = self.last[-1]
        if (self.era, self.came, room, at, line.of) != source or not 0 <= self.clock() - at <= 90:
            return
        if not line.of or set(line.of) & (self.shelf.gone.keys() | self.shelf.over):
            return
        if (room.may_hear(line.hear) and self.shelf.who_may(line.of) == line.hear
                and not any(shares(row["find"], line.text) >= .5 for row in self.shelf.gone.values() if "find" in row)):
            return line

    async def run(self, _name, args):
        """As ``outside.Outside`` answers: a ``status``, the words, and how to take them."""
        if self.withheld_for_visit:
            return dict(status="withdrawn", text="Set aside for this visit.")
        question, room, era = args["question"], self.room(self.clock()), self.era
        # A local prefetch may have only a raw microphone transcript. Use
        # its topic for lexical matching, never as a substitute for the
        # actual question, speaker, dates, or access checks.
        args = dict(args)
        topic = args.pop("_shelf_question", question)
        visitor = args.pop("_visitor_question", False)
        again = args.pop("_just_read", None)
        self.counts["asked"] += 1
        if self._her_dream(question):
            return dict(status="found", text=self.dreamt().removeprefix(MARK).removesuffix(NOW_AND_THEN).strip())
        old = None if self.talks is None else await self.talks.look(args, room, self._asks(room))
        if self.era != era:
            return dict(status="forgotten", text="That was to be forgotten.")
        if old and old.sure and self.talks.first(args):  # somebody's words or a certain day, which neither her book nor her store has
            return self._from(old, room)
        fits = await asyncio.to_thread(self.shelf.find, topic, room)
        near = [line for fit, line in fits if fit >= max(FITS, .8 * fits[0][0])][:3]
        only = [line for line in near if not any(ident.startswith("M-") for ident in line.of)]  # what her store does not have
        answer = recent = None
        if not (only or fits and fits[0][0] >= PLAIN):
            if visitor and again and self.room(self.clock()) == room:
                recent = self._just_read(again, room)
            answer = recent or await self._recall(question, room, visitor=visitor)
        if self.era != era:
            return dict(status="forgotten", text="That was to be forgotten.")
        found, tell = [answer] if answer else only or near, FOUND
        if not found and old and old.sure:
            return self._from(old, room)
        if not found:  # what is kept here alone her store can't know of, and if nobody answers there it knows of nothing
            found, tell = [line for fit, line in fits if fit >= LOOSE and (answer is None or not any(ident.startswith("M-") for ident in line.of))][:2], MAYBE
        if not found and old:
            return self._from(old, room)
        if not found:
            return dict(status="nothing", text=NOTHING) if answer is not None or self.store is None else dict(status="no_answer", text=AWAY)
        self.last += [(self.clock(), line) for line in found]
        self.counts["found"] += 1
        source = None
        if visitor and answer and not recent and answer.of:
            source = era, self.came, room, self.last[-1][0], answer.of
        return Recollection(" ".join(self.told(line) for line in found), tell, found, source=source)

    def _asks(self, room):
        """Whoever has just spoken, if they are surely here."""
        row = next((r for r in reversed(self.turns) if r["who"] != LOOPY), None)
        return row["who"] if row and row["who"] in room.names and self.clock() - row["at"] < STAYS_S else ""

    def _from(self, old, room):
        now = self.room(self.clock())
        if now.strangers or now.names - room.names or room.face and not now.face:  # somebody has come in while she was thinking
            return dict(status="no_answer", text=AWAY)
        self.counts["found"] += 1
        return dict(status="found", text=old.text, tell=old.tell)

    async def knows(self, question):
        """What there is to something that she wonders about herself, for her helper (``curious``). Nobody hears it, and it doesn't come to her mind by it."""
        fits = await asyncio.to_thread(self.shelf.find, question, self.listening)
        near = [line.text for fit, line in fits if fit >= FITS][:3]
        answer = None if near else await self._recall(question, self.listening)
        return " ".join(near) or (answer.text if answer else "")

    async def _recall(self, question, room, *, visitor=False):
        """The store's answer as a line, () if it has none that may be told here, or None if nobody answered."""
        if self.store is None:
            return None
        who = " and ".join(sorted(room.names)) or "somebody she doesn't know"
        rule = "" if room.names and not room.strangers else " Somebody is listening whom she doesn't know: only use what she could tell anybody, about herself, her body, her games, songs and jokes."
        if visitor:
            # Unlike a tool query, a microphone transcript is addressed TO Loopy.
            # Never assign it to the last speaker when the room is ambiguous.
            speaker = who if len(room.names) == 1 and room.face and not room.strangers else "an unidentified visitor"
            pair = f"In 'you and me' or 'the two of us' the pair is Loopy and {speaker}. " if speaker == who else ""
            if room.strangers or not room.names:
                rule += " Leave other people's names out, even when Loopy can tell this part of her own story."
            context = (f"The question is a direct quote from {speaker} speaking to Loopy. "
                       f"In the question I, me, my refer to that visitor. You in either the question or the memories means Loopy. {pair}"
                       "Give one fact about the person or subject asked about. Use names in the third person. "
                       f"For an unidentified visitor, don't guess who they are or give personal details.{rule} Use at most 35 plain words.")
        else:
            context = f"Loopy asks for herself in the middle of a talk with {who}.{rule} Answer her as 'you', in at most 35 plain words."
        context += " Only if a memory itself says that it was a dream or made up, say so."
        try:
            async with asyncio.timeout(RECALL_S), self.store(self.shelf.threads["hers"]) as store:
                found = await store.recall(question, context)
                self.shelf.threads["hers"] = store.thread
        except (Refused, Lost, TimeoutError, OSError) as wrong:
            self.counts["faults"] += 1
            LOG.warning("Her store does not answer (%s)", str(wrong)[:80] or type(wrong).__name__)
            return None
        ids = [ident for ident, _ in found["sources"]]
        hear = self.shelf.who_may(ids)
        unwanted = any(shares(row["find"], found["answer"]) >= .5 for row in self.shelf.gone.values() if "find" in row)
        if not found["answer"] or not ids or unwanted or self.shelf.gone.keys() & set(ids) or not room.may_hear(hear):
            return ()
        return Line(re.sub(r"\s*[\[(]?\b[MEBF]-[0-9A-Z]{8}\b[\])]?", "", found["answer"]).replace("*", ""), "", hear, tuple(i for i in ids if i.startswith("M-")))

    # The talk.

    def hears(self, now, ident, who, text, *, cut=False, gone=()):
        """``gone`` are the turns that this one took back. Returns those that were told in confidence, which nobody gets to hear again after a sleep."""
        if who not in ("", LOOPY) and not who.startswith("voice "):  # a voice that is known, see ``talk_notes.speaker``
            self.voices[who] = now
        if ident in gone and who != LOOPY:
            self._unsay(now, who, to_forget(text) or "that")
        if not text.strip() or ident in gone:
            return []
        if who == LOOPY:
            self._brought_up(now, text)
        room = self.room(now)
        here = sorted({n for n, (_, until) in self.faces.items() if now - until < NEAR_S} | {n for n, at in self.voices.items() if now - at < NEAR_S})
        teller = LOOPY if who == LOOPY else who if who in here else here[0] if len(here) == len(room.names) == 1 and not room.strangers else ""
        row = dict(ident=ident, who=teller or who or "somebody", at=now, text=text, cut=cut, here=here, strangers=room.strangers, secret=False)
        if who != LOOPY and confided(text):
            self.secret = now + SECRET_S, row["who"]
            for old in reversed(self.turns):
                if now - old["at"] > SECRET_S or old["who"] not in (LOOPY, row["who"]):
                    break
                old["secret"] = True
        answered = next((r["secret"] for r in reversed(self.turns) if r["who"] != LOOPY), False)
        row["secret"] = now < self.secret[0] and (answered if who == LOOPY else row["who"] == self.secret[1])
        fresh = [] if not row["secret"] else [r["ident"] for r in (*self.turns, row) if r["secret"] and not r.get("told")]
        for r in (*self.turns, row):
            r["told"] = r["secret"]
        self.turns, self.changed = [*self.turns, row], True
        return fresh

    def _unsay(self, now, who, what):
        """Somebody has asked to forget, by their words (``talk_notes.to_forget``). The notes of the talk take back what they have, and what was told in confidence they don't have any
        more. Without this it would stay here and go into the night, also after "forget me". One turn too many costs little."""
        rows, theirs, words, anybody = [], False, gist(what), who == "" or who.startswith("voice ")
        for r in self.turns:
            theirs = r["secret"] and (theirs if r["who"] == LOOPY else what == "all" or anybody or r["who"] in (who, "somebody"))  # her answer goes with it
            rows += [r] * theirs
        if what == "that":
            last = next((r for r in reversed(self.turns) if r["who"] != LOOPY), None)
            rows = [r for r in rows if now - r["at"] < THAT_S] if last in rows else []
        elif what not in ("me", "all"):
            rows = [r for r in rows if any(alike(w, k) for w in gist(r["text"]) for k in words)]
        self.withdraw({r["ident"] for r in rows})

    def withdraw(self, idents):
        if idents:
            self.turns, self.changed = [r for r in self.turns if r["ident"] not in idents], True

    def _brought_up(self, now, text):
        """Whether her words were about something that she had in mind to come back to. Then it has had its day."""
        said = gist(text)
        for key, line in [*self.offered.items()]:
            telling = [w for w in gist(line.text) if not alike(w, line.subject.casefold())]
            if sum(any(alike(w, k) for k in said) for w in telling) >= (.4 * len(telling) if line.subject == DREAM else min(2, len(telling))):
                del self.offered[key]
                self.last.append((now, line))
                today = dict.fromkeys(line.of, time.time())
                self.shelf.said |= today
                self.todo.append(lambda today=today: self._write_said(today))

    def _write_said(self, today):
        with self.shelf.change("said", dict) as said:
            said |= today

    # What is let go.

    def forget(self, what):
        """The same for her past talks, if she has them: what goes out of her book goes out of those as well, and what only they have goes, too."""
        if self.talks is None:
            return self._forget(what)
        room, words, mine = self.room(self.clock()), gist(what.strip().casefold()), what.strip().casefold() in ("me", "myself")
        that = not words and not mine and bool(self.talks.lately()) and (not self.last or self.talks.last[-1][0] > self.last[-1][0])  # the last thing she told was out of an old talk
        self.let_go = []
        how = None if that else self._forget(what)
        if not room.names or what.strip().casefold() in ("everything", "all", "the room") or how is not None and how[0] != "forgotten":
            return how
        if mine and len(room.names) > 1:
            return how
        write = self.talks.forget("" if mine else " ".join(words), me=next(iter(room.names)) if mine else "", that=that, texts=self.let_go)
        if write is None:
            return how
        from loopy.history.find import MEANT, about
        name, names = next(iter(room.names)), {n.casefold() for n in self.names()}
        self.withdraw([r["ident"] for r in self.turns if (r["who"] == name if mine else words and about(words, r, names) >= MEANT)])  # the talk's own notes reach back an hour, and this talk may be longer
        self.todo.append(write)
        self.era += 1
        return how or ("forgotten", GONE)

    def _forget(self, what):
        """Take out what somebody asks to forget, in the words of the voice's tool: "me", "that", "everything" or what it is about. Returns what came of it and how
        to say so, or None if nothing here was meant. A "forget it" that only means "never mind" has not come this far: her helper knows the difference, and a word in the talk does not."""
        now, room = self.clock(), self.room(self.clock())
        lately = [line for at, line in self.last if now - at < THAT_S]
        what, words = what.strip().casefold(), gist(what)
        if what in ("me", "myself"):
            name = next(iter(room.names)) if len(room.names) == 1 else ""
            lines = [line for line in self.shelf.lines() if name and (line.subject == self.shelf.called(name) or line.hear == (name,))]
        elif words:
            fits = self.shelf.find(what, room)
            lines = [line for line in lately if shares(what, line.text) >= .5][-1:] or [line for fit, line in fits if fit >= max(MEANT, .8 * fits[0][0])]
        else:
            lines = lately[-1:]
        ids = {ident for line in lines for ident in line.of}
        if not room.names or what in ("everything", "all", "the room"):  # those are the talk and the faces. Her past is not one person's to take
            return None
        if not ids and words and what not in ("me", "myself") and self.store is not None:  # her store may have it, and is asked for it tonight
            self.todo.append(self.shelf.forget_about(what, sorted(room.names)))
            self.era += 1
            return "forgotten", ON_ITS_WAY
        if not ids:
            return None
        if len(ids) > AT_ONCE and what not in ("me", "myself"):
            return "which_one", WHICH
        self.let_go = [line.text for line in lines]
        day = f"{datetime.now():%-d %B %Y}"
        write, outside = self.shelf.forget(ids, f"On {day} somebody at home asked Loopy out loud to forget this, and she agreed. It is theirs to decide, so please erase it. "
                                                "A correction is not enough, because it would keep the very thing that they want gone.", listed=len(ids) > AT_ONCE)
        self.todo.append(write)
        if outside and self.store is not None and len(ids) <= AT_ONCE:  # or it would be back tomorrow, out of another memory that says the same
            self.todo += [self.shelf.forget_about(line.text, others=True) for line in lines]
        self.era += 1
        self.last = deque([(at, line) for at, line in self.last if not ids & set(line.of)], maxlen=8)
        self.offered = {key: line for key, line in self.offered.items() if not ids & set(line.of)}
        self.counts["forgotten"] += 1
        return "forgotten", (LISTED if len(ids) > AT_ONCE else ON_ITS_WAY) if outside else GONE

    # The disk, which may take its time.

    async def attend(self):
        """Write down what has changed, for as long as Play runs, and the rest at the end of it."""
        last = self.clock()
        try:
            while True:
                await asyncio.sleep(.5)
                while self.todo:
                    if not await self._try(work := self.todo.popleft()):
                        self.again.append(work)
                if self.changed and self.keeps and self.clock() - last > WRITES_S:
                    last, self.changed = self.clock(), False
                    self.changed = not await self._try(self._day()) or self.changed
        finally:
            for work in (*self.again, *self.todo, *([self._day()] if self.changed and self.keeps else ())):
                self._now(work)

    async def _try(self, work):
        return await asyncio.to_thread(self._now, work)

    def _now(self, work):
        """Whether it went through. Whatever is wrong with those files, the talk goes on. What was not written is tried once more when she goes to bed, or what she has
        forgotten would be back tomorrow."""
        try:
            work()
        except Exception as wrong:
            self.counts["faults"] += 1
            LOG.error("Her memory could not be written (%s)", type(wrong).__name__)
            return False
        return True

    def _day(self):
        ahead = time.time() - self.clock()
        rows = [{k: v for k, v in r.items() if k not in ("ident", "told")} | dict(at=datetime.fromtimestamp(r["at"] + ahead).astimezone().isoformat(timespec="seconds")) for r in self.turns]
        return lambda: self.shelf.write(f"days/{self.day}", dict(id=self.day, turns=rows))

    def names(self):
        """Whose names go to nobody outside."""
        return [name for page in self.shelf.book["pages"] if page.get("person") for name in (page["subject"], *page.get("also", ()))]

    def status(self):
        return dict(self.counts, **({"talks": self.talks.status()} if self.talks is not None else {}), **self.shelf.status(), turns=len(self.turns), here=len(self.listening.names), strangers=self.listening.strangers)

