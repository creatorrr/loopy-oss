"""What stands on the small screen that Loopy wears on her chest. Everybody can read it but she.

    chest = Chest(screen, facts, tell, folder)
    chest.wish("write", "soup at eight")     what somebody has asked for. Answers at once, as for any function
    chest.wish("draw", "a sulking kettle", "No comment")   what she draws herself, if there is an ``artist`` (``providers.draws``). It comes up when it is done
    chest.heard(own, words, over)            every caption, hers and theirs, as it grows
    await chest.attend()                     for as long as Play runs

Three things may stand there, and the first that there is does: what somebody has dictated or she has written herself, until
it is taken down, a word for the guessing game, and "Not in." while she sleeps. Words of her own stand under another heading, step aside for a game without a question and for her sleep, and don't stay there after Play. Otherwise
it shows her lighthouse. By itself nothing changes while somebody is on the telephone. A drawing of hers stands before all that, until something else is wanted there, a game begins or she sleeps, and is
kept nowhere. What somebody has dictated steps aside for one only if they say that it may, and comes back after it.

The voice is told in a quiet note what stands there, because somebody may speak to her about it, and part of it is in her own hand. Only of the word for the game it hears no more
than that one is up. That word is in no log, no status and no answer of a function until the game is over, and until then the voice gets no picture either: there may be a mirror.

The chest gets no host. ``facts`` gives it a few things that it has to know, and there is no way from here to anything that moves.
"""

from __future__ import annotations

import asyncio
import difflib
import itertools
import json
import logging
import math
import os
import random
import re
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from loopy.contracts.wall import wall
from loopy.judgment.meant import LOOPY, NOT_OURS
from loopy.operator import chest_cards as cards
from loopy.operator.chest_sketch import title_high
from loopy.providers.gpt_context import encode
from loopy.providers.her_will import HUSHES, SAD
from loopy.runtime.runtime import State

LOG = logging.getLogger("loopy.chest")
EVERY_S = .5
LONGEST = 120  # letters of a message
DRAWS_S = 45.  # nobody waits longer for a drawing
FRESH_S = 3.  # the picture it is drawn from is no older
STILL_S = 600.  # so often the screen hears that all this is still true. After 15 minutes without a word it takes it down by itself
AGAIN_S = 6.  # before a picture is sent once more that didn't get there
CALL_S, ON_PHONE_S = 45., 60.  # by the lines of so many seconds somebody is on the telephone, and so long after the last sign of it they still may be
LONG_S = 600.  # the longest game
BLURTS_S, SWAPS = 15., 2  # who says the word so soon after it went up has read it aloud. Then another one goes up, so often at most
LATE_S = 40.  # so long after a game its word can still be asked for
ASKS_S, ASIDE_S = 3., 90.  # a yes to "shall I take it down for that?" comes after she has asked, and by then
DICTATED_S = 300.  # what somebody dictates people here have said not longer ago than this
SMALL = frozenset("the and for with you your are was will has have that this from".split())
FIGURES = {word: str(first + step * n) for words, first, step in (
    ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen", 0, 1), ("twenty thirty forty fifty sixty seventy eighty ninety hundred", 20, 10),
    ("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth", 1, 1), ("twentieth thirtieth", 20, 10),
    ("oh", 0, 1), ("noon", 12, 1), ("midnight", 12, 1), ("half", 30, 1), ("quarter", 15, 1)) for n, word in enumerate(words.split())}
KNOWS_S = 12.  # after waking, before the voice is told. She'd say hello with it otherwise
ABOUT_IT = re.compile(r"\b(?:chest|screen|belly|tummy|display)\b", re.I)  # but at once if they speak of it
BEGINS_S, PAUSE_S, OWES_S = 3., 2.5, 20.  # so long she has to say something about it by herself, and the others to answer her, before she is asked to. After this it's too late for that
MISSED_S = 12.  # and so long after somebody has asked for something it should stand there
AWAKE_S, HUSHED_S, SAD_S, TALKED_S, QUIET_S = (240., 700.), 1200., 1800., 120., 6.  # when she may propose a game: so long after waking and after such words, and in a pause of a talk
GAMES_S, UNWANTED = (600., 1000.), 2  # so long after a game or an offer she may offer one again, but not after so many offers in a row that nobody took up
WORDS = """TOASTER, GARDEN GNOME|gnome, TUBA, CACTUS, RUBBER DUCK|rubber ducky, BAGPIPES|bagpipe, SPAGHETTI, UMBRELLA, FLAMINGO, DISCO BALL|mirror ball, PICKLE, SNOWMAN, MUSTACHE|moustache, WIG,
PLUNGER, HAMMOCK, KAZOO, WAFFLE, PENGUIN, VOLCANO, SUBMARINE, UNICYCLE, CUCKOO CLOCK, SCARECROW, ACCORDION, TEAPOT, MEATBALL, VACUUM CLEANER|vacuum|hoover, TRAFFIC CONE, BOWLING BALL, COWBOY HAT,
FALSE TEETH|dentures, HOT DOG, WINDMILL, PARROT, HEDGEHOG, OCTOPUS, GIRAFFE, LLAMA, SNAIL, DRAGON, PIRATE, MUMMY, DOORSTOP|door stopper, SNOW GLOBE, ESCALATOR, BATHTUB, TOILET BRUSH, SOCK, PINEAPPLE,
BROCCOLI, LOBSTER, GOLDFISH, KANGAROO, SLOTH, CAMEL, MUSHROOM, YO-YO, JUKEBOX, LAVA LAMP, TREADMILL, CATAPULT, TROMBONE, SCREEN"""
GIVES_UP = re.compile(r"\b(?<!never )(?<!not )(?<!n['’]t )(?:i give up|i['’]m giving up|i surrender|i['’]ve got nothing|you win|you['’]ve got me)\b", re.I)
THATS_IT = re.compile(r"\b(?:that['’]s it|you(?:['’]ve| have) got it|you guessed it|bingo)\b", re.I)  # whatever else means the same her helper sees
IS_NOT = re.compile(r"(?:\b(?:not|almost|nearly|if|until|when|is)|n['’]t)\W+(?:\w+\W+)?$", re.I)

# For her helper, who passes it on, and for her.
UP = "It's going up and stands there in two seconds. She tells them in her own words what she's wearing now, and that everybody who comes by can read it."
WAITS = "Her screen doesn't answer just now. It goes up by itself as soon as it does. She can say so."
TOO_LONG = f"Not up. It's too long for the screen: {LONGEST} letters at most, better thirty. Ask for a shorter one."
LETTERS = "Not up. The screen has Latin letters and figures only. Call it again with the same words in those."
DOWN, NOTHING = "It's gone from her chest. Nothing is open.", "Nothing of theirs is up there. Nothing is open."
DOWN_LATER = "Her screen doesn't answer just now, so it still stands there. It goes by itself as soon as it does. She can say so."
PLAYS = "A word is going up. Everybody can read it. Neither you nor she knows it, and nobody can find it out for her. She asks her first yes-or-no question now, and only that."
NO_SCREEN = "Her screen doesn't answer, so there's no word up and no game just now."
IN_THE_WAY = "Not yet: a message stands there that somebody has dictated. She asks whether it may step aside for a game. If they say yes, call play again. It comes back afterwards."
NO_PEEKING = "Not while a word is up on her chest: she'd see it. It has to wait until the game is over."
DRAWS = "She's drawing it now. That takes about ten seconds, and it comes up by itself. Nothing is open. She says one short thing meanwhile, and nothing yet of what it looks like."
DRAWS_ALREADY = "She's still drawing the last one. One at a time."
NO_PENCILS = "She has drawn enough for today: the pencils are blunt. She says so in her own way."
MESSAGE_IN_THE_WAY = "Not yet: a message stands there that somebody has dictated. She asks whether it may step aside for a drawing. If they say yes, call draw again. It comes back afterwards."
NOT_IN_A_GAME = "Not while a word for the game is up. She can draw when that is over."
SMUDGED = "Nothing came of your drawing, and what stood on your chest still does.", "Say so with a shrug, in a few dry words of your own. They can ask for it again."
PROPOSE = ("If you feel like it, ask them once, in a few words of your own, whether they'd like a round of the chest game: a word on your chest that they can read and you can't. "
           "Anything but a clear yes is a no, and then you let it be. Or say nothing.")
REACT = "Say something about it, short, in your own way."
# What she may have to say about something, and by which words she has done that although she had begun before it was so
WEARS = "Tell them in a few words of your own what you're wearing now, and that everybody can read it.", re.compile(r"\w+\W+\w+\W+\w+")
BEGINS = "Ask them your first yes-or-no question now, and nothing else.", re.compile(r"\?")
ENDS = REACT, None
DRAWN = "You can't see it yourself. Say one short thing to go with it, like a painter who has turned the easel round. Don't describe it, don't ask how they like it.", None


@dataclass(frozen=True)
class Facts:
    """All that the chest knows of the rest of her."""
    awake: bool = False
    wakes: bool = False  # whether somebody listens for "Hey Loopy" while she sleeps
    voice: tuple | None = None  # which connection of the voice there is, another one after each loss of its memory, or None
    quiet: bool = False  # nobody says anything, she neither
    phone: bool = False  # somebody here is on the telephone or in a video call
    low: bool = False  # somebody here is sad, or cross with her, or has her in their hands and no mind for a game
    taken: bool = False  # she has just begun something else that nobody has asked for


@dataclass(frozen=True)
class Message:
    text: str
    at: datetime
    hers: bool = False  # her own words, and nobody has dictated them


@dataclass(frozen=True)
class Drawing:
    what: str  # as it was asked for
    title: str  # in her own hand below it
    picture: object
    number: int  # so that a second one of the same is another


@dataclass
class Game:
    word: str  # as it stands there
    says: re.Pattern  # what of it anybody may say
    since: float
    asked: bool = False  # whether she has said anything since
    swaps: int = 0


def patterns():
    """{word: what counts as saying it}"""
    out = {}
    for row in WORDS.replace("\n", " ").split(","):
        word, *others = (part.strip() for part in row.split("|"))
        said = "|".join(re.sub(r"[ -]", r"[\\s-]*", w.casefold()) for w in (word, *others))
        out[word] = re.compile(rf"(?<!\w)(?:{said})(?:e?s|['’]s)?(?!\w)", re.I)
    return out


def words_of(text):
    """Its words, with every figure as a figure, however it was written: also 45 for "forty five", and 12 and 45 for "quarter to one"."""
    out = [FIGURES.get(w, "ok" if w == "okay" else w) for w in re.findall(r"\d+|[^\W\d_]+", text.casefold())]
    more = []
    for a, b, after in zip(out, out[1:], [*out[2:], ""], strict=False):
        if a.isdigit() and b.isdigit():
            more += [str(int(a) + int(b))] * (len(b) == 1 and len(a) == 2 and a[0] > "1" and a[1] == "0") + [str(100 * int(a))] * (b == "100")
        elif a.isdigit() and b == "to" and after.isdigit():
            more += [str(60 - int(a)), str((int(after) - 2) % 12 + 1)]
    return out + more


def put(file, text):
    """Only its owner can read it, and nobody ever finds half of it."""
    file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fresh = file.with_suffix(".new")
    fresh.touch(mode=0o600)
    fresh.write_text(text)
    os.replace(fresh, file)


def finished(text, over):
    """The sentences in it that are over."""
    return [s for s in re.findall(r"[^.!?…]+[.!?…]+|[^.!?…]+$", text) if over or s[-1] in ".!?…"]


class Chest:
    def __init__(self, screen, facts, tell, folder=None, *, clock, today=wall, rng=None):
        """``tell(content, response)`` gives the voice a quiet note, or with ``response`` an occasion to say something. ``folder`` keeps what somebody has dictated beyond the end of Play."""
        self.screen, self.facts, self.tell, self.clock, self.today = screen, facts, tell, clock, today
        self.file = Path(folder) / "chest.json" if folder else None
        self.words, self.rng = patterns(), rng or random.Random()
        self.message, self.played = self._read()
        self.writing, self.unwritten = None, False
        self.game, self.last = None, ("", -math.inf)  # the word of the last game, and when that was over
        self.aside = self.aside_asked = -math.inf  # until when a message steps aside, and when she was to ask whether it may
        self.stands, self.stood, self.said_at = None, None, -math.inf  # what the glass shows, what it showed before, and when the screen last heard from here
        self.next_at, self.was_up, self.own = -math.inf, False, 0  # when it may be tried again, whether the screen was there a moment ago, and how often it had put up a picture of its own
        self.wanted_at, self.asked, self.missed = None, False, False  # since when something else is wanted, whether somebody has asked for that, and whether they know that it hasn't come
        self.now = Facts()
        self.phone_at, self.talked_at = -math.inf, -math.inf
        self.voice, self.voice_at, self.told = None, -math.inf, ()  # whom it is told to, since when, and of which card
        self.texts, self.skip = {True: "", False: ""}, {True: "", False: ""}  # the captions so far, and what of them was said before the word went up
        self.lines = deque(maxlen=200)  # [when, what] of all that people here have said lately
        self.owes, self.began_at = None, -math.inf  # (since when, one of ``WEARS``, ``BEGINS`` and ``ENDS``) if she has something to say, and when her newest line began
        self.quiet_at, self.rests, self.awake_at = math.inf, -math.inf, math.inf
        self.proposes, self.offered_at, self.apart, self.offers = self.rng.uniform(*AWAKE_S), -math.inf, 0., 0  # and how many offers in a row have come to nothing
        self.serial, self.sending, self.wrong, self.ident = 0, None, set(), ""
        self.artist, self.drawing, self.draws, self.drawings = None, None, None, 0  # who writes the shapes, what she has drawn, the task that is at it, and how many there were
        self.tried, self.going = None, None  # the card that ``ident`` belongs to, and the one that is on its way to the glass

    # What is kept.

    def _read(self):
        try:
            kept = json.loads(self.file.read_text()) if self.file else {}
            message = kept.get("message")
            return (Message(str(message["text"]), datetime.fromisoformat(message["at"]), message.get("hers") is True) if message else None), [w for w in kept.get("played", ()) if w in self.words]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None, []

    def _write(self):
        """Beside the loop, one after the other, and in the end what is the case then."""
        self.unwritten = self.file is not None
        if self.unwritten and (self.writing is None or self.writing.done()):
            self.writing = asyncio.get_running_loop().create_task(self._keep(), name="chest-file")

    async def _keep(self):
        while self.unwritten:
            self.unwritten = False
            kept = json.dumps(dict(message=self.message and dict(text=self.message.text, at=self.message.at.isoformat(), hers=self.message.hers), played=self.played), ensure_ascii=False)
            try:
                await asyncio.to_thread(put, self.file, kept)
            except OSError as wrong:
                LOG.warning("What stands on her chest could not be kept (%s)", type(wrong).__name__)

    # What somebody asks for.

    def wish(self, what, words="", title="", in_view=False):
        now, up = self.clock(), self.screen.up
        if what == "draw":
            return self._draw(words, title, in_view, now)
        if what == "write":
            text = " ".join(words.split()).strip("\"“”")
            if len(text) > LONGEST:
                return dict(accepted=False, status="too_long", result=TOO_LONG)
            if not text or not cards.has_letters(text):
                return dict(accepted=False, status="not_up", result=LETTERS)
            if cards.laid(text) is None:
                return dict(accepted=False, status="too_long", result=TOO_LONG)
            over = f" {self._ends()}" if self.game else ""
            self.message, self.aside = Message(text, self.today(), not self._dictated(text, now)), -math.inf
            self._no_drawing()
            self._write()
            self._change(now, told=not up)
            self._owe(WEARS if up else None)
            return dict(accepted=True, status="going_up" if up else "waiting", result=(UP if up else WAITS) + over)
        if what == "take_down" and self.game is None and self._no_drawing():
            self._change(now, told=not up)
            return dict(accepted=True, status="taken_down" if up else "waiting", result=DOWN if up else DOWN_LATER)
        if what == "take_down" and self.game is None:
            if self.message is None:
                return dict(accepted=False, status="nothing_there", result=NOTHING)
            self.message = None
            self._write()
            self._change(now, told=not up)
            return dict(accepted=True, status="taken_down" if up else "waiting", result=DOWN if up else DOWN_LATER)
        if what == "play":
            if self.game is not None:
                return dict(accepted=False, status="already_handled", result="A word is up already. Nothing is open.")
            if not up:
                return dict(accepted=False, status="unavailable", result=NO_SCREEN)
            waited = now - self.aside_asked
            if self.message is not None and not self.message.hers and not (ASKS_S < waited < ASIDE_S and self.talked_at > self.aside_asked):
                self.aside_asked = self.aside_asked if waited < ASIDE_S else now
                return dict(accepted=False, status="ask_first", result=IN_THE_WAY)
            self._play(now)
            self._owe(BEGINS)
            return dict(accepted=True, status="word_is_up", result=PLAYS)
        if self.game is None:
            word, when = self.last
            return dict(accepted=False, status="already_over", result=f"It's over already. The word was “{word}”." if now - when < LATE_S else "No word is up.")
        return dict(accepted=True, status="over", result=self._ends())

    def _dictated(self, text, now):
        """Whether people here have said most of these words lately. Then it stands there as theirs, and else as her own."""
        lines = [words_of(line) for at, line in self.lines if now - at < DICTATED_S]
        if any(w[0] > "\u024f" for line in lines[-2:] for w in line):
            return True  # dictated in letters that her screen hasn't got, so what stands there is written in others
        said = sum(lines, words_of(self.message.text) if self.message else [])
        heard, run, figures = {*said}, "".join(said), "".join(w for w in said if w.isdigit())
        words = words_of(text)
        if any(any(c.isdigit() for c in w) and w not in heard and w not in figures and w.strip("0") for w in words):
            return False  # a figure that nobody has said is the worst of all to have wrong, and nobody is to have it put into their mouth
        words = [w for w in words if (len(w) > 2 or w.isdigit()) and w not in SMALL] or words
        known = sum(w in heard or len(w) > 3 and w in run or w.isdigit() or bool(difflib.get_close_matches(w, heard, 1, .75)) for w in words)
        return 3 * known >= 2 * len(words)

    # What she draws.

    def _draw(self, what, title, in_view, now):
        what, title = " ".join(what.split()), " ".join(title.split()).strip("\"“”")[:30]
        refused = lambda status, result: dict(accepted=False, status=status, result=result)  # noqa: E731
        if self.artist is None or not self.screen.up:
            return refused("unavailable", "Her screen doesn't answer, so there's nothing to draw on just now.")
        if self.game is not None:
            return refused("not_now", NOT_IN_A_GAME)
        if self.draws is not None and not self.draws.done():
            return refused("already_handled", DRAWS_ALREADY)
        if self.artist.broke:
            return refused("not_now", NO_PENCILS)
        if not what:
            return refused("not_up", "Say in words what is to be on it, and call it again.")
        if self.message is not None and not self.message.hers and now > self.aside:
            waited = now - self.aside_asked
            if not (ASKS_S < waited < ASIDE_S and self.talked_at > self.aside_asked):
                self.aside_asked = self.aside_asked if waited < ASIDE_S else now
                return refused("ask_first", MESSAGE_IN_THE_WAY)
        self.draws = asyncio.get_running_loop().create_task(self._drawn(what, title, in_view), name="chest-draws")
        return dict(accepted=True, status="drawing", result=DRAWS)

    async def _drawn(self, what, title, in_view):
        picture = None
        try:
            async with asyncio.timeout(DRAWS_S):
                picture = await self.artist.draw(what, title, seen=in_view)
        except Exception as why:
            LOG.warning("Nothing came of a drawing (%s)", type(why).__name__)
        now = self.clock()
        if self.game is not None or not self.now.awake:
            return  # she has begun something else meanwhile, or sleeps
        if picture is None:
            return self._note(*SMUDGED)
        self.drawings += 1
        self.drawing, self.aside, self.aside_asked = Drawing(what, title, picture, self.drawings), math.inf, -math.inf  # her own words go, and what is dictated comes back
        if self.message is not None and self.message.hers:
            self.message = None
            self._write()
        self._change(now)
        self._owe(DRAWN)

    def _no_drawing(self):
        """It goes, also if she is still at it. Whether there was one."""
        there, self.drawing = self.drawing is not None or self.draws is not None and not self.draws.done(), None
        if self.draws is not None:
            self.draws.cancel()
        if there:
            self.aside = -math.inf
        return there

    def _owe(self, what):
        self.owes = what and (self.clock(), *what)
        self._paid()

    def _paid(self):
        """Whether she has said by herself what she had to say."""
        if self.owes is not None:
            since, _, words = self.owes
            if self.began_at > since and len(self.texts[True].split()) > 1 or words is not None and self.began_at > since - BEGINS_S and words.search(self.texts[True]):
                self.owes = None

    def _change(self, now, told=False):
        """Somebody wants something else to stand there. ``told``: they know already that the screen doesn't answer."""
        self.wanted_at, self.asked, self.missed, self.next_at = now, True, told, -math.inf

    # The guessing game.

    @property
    def secret(self):
        """Whether a word stands there that she must not find out."""
        return self.game is not None

    def _play(self, now, swaps=0):
        left = [w for w in self.words if w not in self.played]
        if not left:
            self.played = self.played[-len(self.words) // 3:]
            left = [w for w in self.words if w not in self.played]
        self._no_drawing()
        word = self.rng.choice(left)
        self.played.append(word)
        self._write()
        self.game, self.aside = Game(word, self.words[word], now, swaps=swaps), math.inf
        self.offered_at, self.apart, self.offers = now, self.rng.uniform(*GAMES_S), 0
        self.skip = dict(self.texts)
        self._change(now)

    def _over(self):
        """The game is over. Returns what the word was, in words for her."""
        word, now = self.game.word.casefold(), self.clock()
        self.game, self.last, self.aside, self.aside_asked = None, (word, now), -math.inf, -math.inf
        self._change(now)
        self._owe(ENDS)
        return f"The game is over and the card is gone. The word was “{word}”."

    def _ends(self):
        """The same, when somebody wants it. She has to hear the word herself, whatever her helper makes of the answer."""
        said = self._over()
        self._note(said)
        return said

    def heard(self, own, text, over=True):
        """A caption so far, hers or somebody else's. ``over`` once nothing more comes of it."""
        before, self.texts[own], now = self.texts[own], text, self.clock()
        if not own:
            if self.lines and before and text.startswith(before) and self.lines[-1][1] == before:
                self.lines.pop()
            self.lines.append([now, text])
        if own:
            self.began_at = now if text.strip() and (not before or not text.startswith(before)) else self.began_at
            self._paid()
        else:
            self.talked_at = now
            if ABOUT_IT.search(text) and self.voice is not None:
                self.voice_at = -math.inf
            if over and HUSHES.search(text):
                self.rests = max(self.rests, now + HUSHED_S)
            if over and SAD.search(text):
                self.rests = max(self.rests, now + SAD_S)
        if (game := self.game) is None:
            return
        before = self.skip[own]
        new = text[len(before):] if before and text.startswith(before) else text
        said = any(over or m.end() < len(new) for m in game.says.finditer(new))  # "car" may still become "carpet"
        sentences = finished(new, over)
        if own:
            if said:
                return self._note(f"You've said it! {self._over()} You've got it, and they can see that.")
            if any(GIVES_UP.search(s) and not s.endswith("?") for s in sentences):
                return self._note(f"You've given up. {self._over()}")
            game.asked = game.asked or bool(new.strip())
        elif said:
            if not game.asked and now - game.since < BLURTS_S and game.swaps < SWAPS:
                self._play(now, game.swaps + 1)
                self._owe(BEGINS)
                return self._note("Somebody has just read the word out loud, so that one doesn't count. Another one is up now, and you don't know that one.")
            return self._note(f"Somebody has said the word out loud. {self._over()}")
        elif game.asked and any((m := THATS_IT.search(s)) and not IS_NOT.search(s[:m.start()]) and not s.endswith("?") for s in sentences):
            return self._note(f"They say that's it. {self._over()}")

    def enough(self, at):
        """The quick decision has understood from a line that ended ``at`` that the game is over, whatever its words were: "enough riddles, the kettle sings"."""
        if self.game is not None and self.game.asked and at > self.game.since:
            self._note(f"The people here have ended it. {self._over()}")

    def forbids(self, name):
        """Why something else that she can do has to wait, or "". A picture for her album, a page to read or her pictures of the room might show her the word."""
        return NO_PEEKING if self.secret and name in ("take_picture", "read_text", "where_is") else ""

    # What stands there.

    def wanted(self, now):
        """What should stand there, by rank."""
        if self.drawing is not None:
            return "drawing", self.drawing.number
        if self.message is not None and now > self.aside and (self.now.awake or not self.message.hers):
            return "message", self.message.text, cards.stamp(self.message.at, self.today()), self.message.hers
        if self.game is not None:
            return "word", self.game.word, self.game.since
        return ("rest",) if self.now.awake else ("not in", self.now.wakes)

    def _picture(self, card):
        kind, *how = card
        if kind == "drawing":
            return self.drawing.picture if self.drawing else cards.rest()
        if kind == "message":
            return cards.message(how[0], self.message.at if self.message else self.today(), self.today(), hers=how[2])
        return cards.word(how[0]) if kind == "word" else cards.not_in(how[0]) if kind == "not in" else cards.rest()

    async def _show(self, card):
        """Puts a card up, or says that the one that is up is still true. Whatever goes wrong with it is tried again later, and nobody waits for that."""
        self.said_at, same = self.clock(), card == self.stands
        if not same:
            self._name(card)
            self.going = card
        try:
            picture = None if same else await asyncio.to_thread(self._picture, card)
            shown = await self.screen.show(picture, self.ident, keep=card[0] == "message")
        except Exception as why:
            self._wrong("show", why)
            shown = False
        self.going = None
        if not shown:
            self.next_at = self.clock() + AGAIN_S
            self.stands = None  # it has forgotten that one, or nobody knows whether the new one got there after all
        elif not same:
            self.stands, self.stood = card, self.stands
            LOG.info("Her chest shows: %s", card[0])  # and never what

    def _name(self, card):
        """A card that is tried once more keeps its name. So a screen that was only slow says that it stands there, and doesn't draw it again."""
        if card != self.tried:
            self.serial += 1
            self.tried, self.ident = card, f"{os.getpid() % 10000}-{self.serial}"

    async def _leave(self):
        """Play is over. Nobody is there any more to wake her or to end a game, so only what somebody has dictated may stay there, or else her lighthouse. Her own
        words come back with her. Another card may be on its way just now, most of all "Not in.", since she falls asleep before the end."""
        self._no_drawing()
        self.game, self.aside, self.now = None, -math.inf, Facts(awake=True)
        card = self.wanted(self.clock()) if self.message is None or not self.message.hers else ("rest",)
        if self.screen.up and (card != self.stands or self.going not in (None, card)):
            self._name(card)
            await self.screen.last(await asyncio.to_thread(self._picture, card), self.ident, keep=card[0] == "message")

    def _step(self, now):
        """Twice a second: what is the case, and what of it has to change on the glass."""
        if self.game is not None and now - self.game.since > LONG_S:  # before anything that may go wrong, since her camera is shut until then
            self._note(f"Nobody has guessed for long. {self._over()}")
        self.now, up = self.facts(), self.screen.up
        self.phone_at = now if self.now.phone else self.phone_at
        self.awake_at = math.inf if not self.now.awake else min(self.awake_at, now)
        self.quiet_at = math.inf if not self.now.quiet else min(self.quiet_at, now)
        self.said_at = -math.inf if up and not self.was_up else self.said_at  # it may have taken its picture down meanwhile
        self.was_up = up
        if self.screen.own != self.own:  # nobody had told it anything for long, or it has been started anew. Or it's being switched off, and then it's gone in a moment
            self.own, self.stands, self.next_at = self.screen.own, None, now + AGAIN_S
        if self.game is not None and not self.now.awake:
            self._over()
        if not self.now.awake:
            self._no_drawing()  # nor does one come up tomorrow that she is still at
        card = self.wanted(now)
        if same := card == self.stands and self.going in (None, card):
            self.wanted_at, self.asked = None, False
        elif self.wanted_at is None:
            self.wanted_at = now
        wants = now - self.said_at > STILL_S if same else self.asked or now - self.phone_at > ON_PHONE_S
        if wants and up and now >= self.next_at and (self.sending is None or self.sending.done()):
            self.sending = asyncio.get_running_loop().create_task(self._show(card), name="chest")

    # What the voice knows of it.

    def _note(self, now, delivery=""):
        """A quiet word about something that has just happened, or with ``delivery`` an occasion to say something."""
        self.tell(dict(kind="your_chest", now=now, **({"delivery": delivery} if delivery else {})), bool(delivery))

    def account(self):
        """What stands there, for her."""
        if self.stands is None:
            return "Nobody can tell what your chest shows just now: the screen doesn't answer."
        kind, *how = self.stands
        if kind == "message":
            return f"Your chest says, {'in words of your own' if how[2] else 'because somebody dictated it'} ({how[1]}), and for everybody who comes by: “{how[0]}”"
        if kind == "drawing":
            return (f"On your chest stands what you have just drawn yourself: {self.drawing.what[:200]}." + f" Below it, in your hand: “{self.drawing.title}”." * bool(title_high(self.drawing.title))
                    + " They can all see it and you can't.") if self.drawing else "Your chest is changing just now."
        if kind == "word":
            return "A word for the game is up on your chest. They can all read it, you can't see it and nobody may tell you. Your camera stays shut meanwhile, so that you can't peek."
        slept = f"While you slept your chest said in your hand: “Not in.{' ‘Hey Loopy’ counts as knocking.' * self.stood[1]}” " if self.stood is not None and self.stood[0] == "not in" else ""
        return slept + "Now it shows your lighthouse, with you as the lamp, the gull on your head and the ship that comes in backwards. No words."

    def _keep_her_informed(self, now):
        voice = self.now.voice
        if voice != self.voice:
            self.voice, self.voice_at, self.told = voice, now, ()
        if voice is None or now - self.voice_at < KNOWS_S or self.stands is not None and self.stands[0] == "not in":
            return
        if self.stands != self.told and (self.stands is not None or now - self.voice_at > 3 * KNOWS_S):
            self._note(self.account())
            self.told, self.stood = self.stands, None
        if self.owes is not None and (waited := now - self.owes[0]) > BEGINS_S and self.told == self.stands == self.wanted(now) and now - self.quiet_at > PAUSE_S:
            (_, what, _), self.owes = self.owes, None
            if waited < OWES_S:
                self._note("The game is over." if what is REACT else "It stands there now.", what)

    def _admit(self, now):
        """Somebody was told that it's going up, and it hasn't."""
        if self.asked and not self.missed and self.wanted_at is not None and now - self.wanted_at > MISSED_S and self.now.voice is not None:
            game = self.game is not None
            if game:
                self._over()
                self.last, self.owes = ("", -math.inf), None  # nobody has seen it, so nobody hears it
            self.missed = True
            self._note("Your screen doesn't answer. " + ("No word is up on your chest, so there's no game." if game else "What they wanted isn't up on your chest. It goes up as soon as it does." if self.message
                                                         else "What stood there may still be there. It goes as soon as it does."), "Say so in a few words.")

    def _propose(self, now):
        """She may ask for a game now and then, in a pause of a talk that goes well."""
        waits = self.texts[True].rstrip().endswith("?") and self.talked_at < self.began_at  # for an answer to a question of hers
        if (self.offers >= UNWANTED or now - self.offered_at < self.apart or waits or not self.screen.up or self.game is not None or self.message is not None or self.now.low or self.now.taken or now < self.rests or now - self.phone_at < ON_PHONE_S
                or now - self.awake_at < self.proposes or now - self.talked_at > TALKED_S or now - self.quiet_at < QUIET_S or self.stands != ("rest",)):
            return
        self.offered_at, self.apart, self.offers = now, self.rng.uniform(*GAMES_S), self.offers + 1
        self.tell(dict(kind="your_chest", now="It's a good moment for a game.", delivery=PROPOSE), True)

    async def attend(self):
        """Nothing here is needed for anything else. So whatever goes wrong is told once and stays here: a service that ends takes all of Play along."""
        running = asyncio.create_task(self._run_screen(), name="chest-screen")
        try:
            try:
                await asyncio.to_thread(lambda: (cards.rest(), cards.not_in(True), cards.word("O")))  # which takes a while, and she is still asleep
            except Exception as why:
                self._wrong("cards", why)
            while True:
                for part in (self._step, self._keep_her_informed, self._admit, self._propose):
                    try:
                        part(self.clock())
                    except Exception as why:
                        self._wrong(part.__name__, why)
                await asyncio.sleep(EVERY_S)
        finally:
            if self.sending is not None:
                self.sending.cancel()
            try:
                await self._leave()
            except Exception as why:
                self._wrong("last", why)
            finally:
                running.cancel()
                await asyncio.gather(running, *(task for task in (self.sending, self.writing, self.draws) if task is not None), return_exceptions=True)
                if (close := getattr(self.artist, "close", None)) is not None:
                    await close()

    async def _run_screen(self):
        try:
            await self.screen.run()
        except Exception as why:
            self._wrong("screen", why)

    def _wrong(self, where, why):
        if where not in self.wrong:
            self.wrong.add(where)
            LOG.error("Something is wrong with her chest: %s (%s)", where, type(why).__name__)

    def status(self):
        """Without any word that stands there."""
        return dict(shows=self.stands and self.stands[0], screen=self.screen.up, battery=self.screen.battery, **({"why": self.screen.why} if self.screen.why else {}),
                    **({"message_since": self.message.at.isoformat(timespec="minutes")} if self.message else {}))


def private_place():
    return Path.home() / ".local/share/loopy/chest"


def screen_for(folder, simulated):
    """The screen that this computer knows of, or in the simulator one that writes its pictures into ``folder``. Also without either Play goes on."""
    from loopy.devices.chest_screen import LINK, Pretended, Sticky

    if simulated:
        return Pretended(Path(folder) / "pictures")
    try:
        where = json.loads((Path(folder) / "screen.json").read_text())
        assert isinstance(where, dict) and isinstance(where["host"], str)
    except (OSError, ValueError, KeyError, AssertionError):
        nobody = Sticky((), {})
        nobody.run, nobody.why = asyncio.Event().wait, "No screen is known yet. Run loopy chest with its address"
        LOG.warning("She wears no screen: none is known yet. loopy chest --at tells the app where it is, and docs/operation.md says what you need")
        return nobody
    return Sticky((str(private_place().parent / "chest-venv/bin/python"), "-I", "-u", str(LINK)), where)


# How it hangs together with the rest. None of this is given to the chest itself.


def on_a_call(mind, now):
    """Whether somebody here talks into a telephone or a video call: their words say so, or one alone talks on and on, not to her, and nobody here answers."""
    lines = mind.judge.read.watcher.listener.lately(now - mind.began, back=CALL_S)
    alone = len(mind.here()) < 2 and len({x.who for x in lines}) == 1 and sum(x.meant.kind in NOT_OURS for x in lines) >= 3 and not any(x.meant.kind == LOOPY for x in lines[-3:])
    return bool(mind.telephoning()) or alone or any({"phone", "on_phone"} & {*x.meant.why} for x in lines[-2:])


def look(host, policy):
    """What the chest may know, as it is now."""
    snap, provider, now = host.runtime.snapshot, host.provider, host.clock()
    mind, wake = getattr(policy, "judging", None), host.wake
    talks = snap.state == State.ENGAGED and provider is not None and getattr(provider, "ready", False)
    return Facts(awake=snap.desired_awake, wakes=wake.detector is not None and wake.error is None,
                 voice=(snap.scope.epoch, getattr(getattr(provider, "reminder", None), "compactions", 0)) if talks else None,
                 quiet=talks and provider.silent and now - provider._last_sent_voice > 1.,
                 phone=mind is not None and on_a_call(mind, now), low=mind is not None and (mind.downcast or mind.carried),
                 taken=not host.hers.free(now))


def easel(host, folder, key, names):
    """Who writes the shapes of what she draws. The newest picture goes along only if nobody in it has asked to be forgotten, and her camera's own one, without the names that are drawn into the voice's."""
    from loopy.providers.draws import Artist

    def glance():
        people = getattr(getattr(host, "keepsake", None), "people", ())  # nobody has looked for faces in this very picture, and they may just have come back
        frame = None if any(p.unkept for p in people) else host.hub.video_snapshot(max_age=FRESH_S)
        return frame and frame.jpeg

    def private():
        return {*names(), *(p.name for p in getattr(getattr(host, "keepsake", None), "people", ()) if p.name)}
    return Artist(key, folder=folder, names=private, glance=glance, clock=host.clock)


def wear(host, policy, folder=None, *, simulated=False, draws=None):
    """Give her the screen. Returns what has to run for that. ``draws`` has the key and the names for ``easel``, if she may draw on it."""
    folder = folder or private_place() / ("simulator" if simulated else "")
    serial = itertools.count(1)

    def tell(content, response):
        provider, runtime = host.provider, host.runtime
        if provider is None or not hasattr(provider, "enqueue_context"):
            return False
        epoch = runtime.snapshot.scope.epoch
        if response and content.get("delivery") == PROPOSE:
            host.hers.begins(host.clock(), "a game")
        return provider.enqueue_context(encode(dict(kind="response_opportunity", content=content) if response else content), provenance=f"chest:{next(serial)}", response=response,
                                        expires_at=host.clock() + (8. if response else 20.), applicable=lambda: runtime.snapshot.scope.epoch == epoch and runtime.snapshot.state == State.ENGAGED)
    host.chest = Chest(screen_for(folder, simulated), lambda: look(host, policy), tell, folder, clock=host.clock)
    host.chest.artist = easel(host, folder, *draws) if draws else None
    return host.chest.attend
