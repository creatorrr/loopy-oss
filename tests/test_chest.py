"""The screen on her chest: whose words stand there, who may know the word for the game, and that nobody notices when it's gone."""

import asyncio
import json
import logging
import math
import os
import random
import struct
import sys
import time
import urllib.error
import urllib.request
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.devices import chest_link
from loopy.devices.chest_screen import LINK, Pretended, Sticky
from loopy.judgment.meant import OTHERS
from loopy.operator import chest_cards as cards
from loopy.prompts.play import play_instructions
from loopy.providers import gpt_tools
from loopy.providers.gpt_context import APPEND_BYTES, encode
from loopy.providers.gpt_live import GPTConfig
from loopy.runtime import chest as c
from loopy.runtime.arguments import GPT_LIVE_MODEL, parser, validate_args
from loopy.runtime.one_thing import OneThing
from tests.test_gemini_runtime import until
from tests.test_gpt_live import rig
from tests.test_play_tools import composing

NOON = datetime(2026, 5, 5, 16, 10).astimezone()
UP = c.Facts(awake=True, wakes=True, voice=(1, 0), quiet=True)
ASLEEP = c.Facts(wakes=True)


# The cards.


def every_card():
    return dict(rest=cards.rest(), asleep=cards.not_in(True), nobody_listens=cards.not_in(False), message=cards.message("Soup at eight", NOON), word=cards.word("GARDEN GNOME"))


def test_every_card_is_upright_and_has_only_the_greys_of_the_paper():
    for name, card in every_card().items():
        dots = np.asarray(card)
        assert dots.shape == (800, 480) and {*np.unique(dots)} <= {0, 85, 170, 255}, name
        assert cards.greys(card) == (name != "message"), name
    assert np.asarray(cards.rest()).tobytes() == np.asarray(cards.rest.__wrapped__()).tobytes()  # the same grain every time, or a picture that is still true would flicker


def test_what_has_to_be_read_from_two_metres_is_large_enough(monkeypatch):
    seen, paper = [], cards.Paper

    class Seen(paper):
        def __init__(self, *how):
            super().__init__(*how)
            seen.append(self)
    monkeypatch.setattr(cards, "Paper", Seen)
    cards.not_in.__wrapped__(True), cards.message("Soup at eight", NOON), cards.message("Bruno, the walrus comes at nine. The harp is with Ada", NOON)
    heights = {text: high for one in seen for text, high in one.heights}
    assert heights["Not in."] > 2 * cards.READS and min(heights[t] for t in ("“Hey Loopy”", "counts as", "knocking.", "Soup")) >= cards.READS
    assert heights["Tue 4:10 PM"] > 6.5 * cards.MINUTE  # and its figures are half as high again
    for word in c.patterns():  # in capitals, which are 1.3 times as high as an "x"
        lines = word.split()
        size = min(150 if len(lines) == 1 else 132, *(100 * (cards.W - 2 * cards.EDGE) * cards.S / cards.font(100, 900).getlength(line) for line in lines))
        assert len(lines) < 3 and .7 * size > 8 * cards.MINUTE, word


def test_a_picture_for_the_panel_lies_on_its_side_in_one_bit_or_four_greys():
    import io

    from PIL import Image
    card = cards.message("Soup at eight", NOON)
    flat = Image.open(io.BytesIO(cards.packed(card)))
    assert flat.size == (800, 480) and flat.mode == "1"
    assert (np.asarray(flat.convert("L")) == np.asarray(card.rotate(90, expand=True))).all()  # as the panel is built in
    grey = Image.open(io.BytesIO(data := cards.packed(cards.rest())))
    assert grey.mode == "L" and len(data) < 80_000 and (np.asarray(grey)[-1, 0], np.asarray(grey).shape) == (np.asarray(cards.rest())[0, 0], (480, 800))


@pytest.mark.parametrize("text, fits", [("Soup at eight", True), ("Café à huit heures, Łukasz!", True), ("8", True), ("x" * 60, False), ("no " * 39, True), ("words " * 40, False), ("आठ बजे सूप", False),
                                        ("soup 🍲", False), ("", False), ("a\x07b", False)])
def test_what_fits_and_has_letters(text, fits):
    assert (cards.message(text, NOON) is not None) == fits


def test_a_day_of_the_week_is_good_for_six_days():
    assert [cards.stamp(NOON, NOON + timedelta(days=d)) for d in (0, 1, 5, 6, 30)] == ["Tue 4:10 PM"] * 3 + ["May 5"] * 2
    assert cards.stamp(NOON.replace(hour=0, minute=5)) == "Tue 12:05 AM" and cards.stamp(NOON.replace(hour=12)) == "Tue 12:10 PM"


# What stands there.


class Glass(Pretended):
    """A screen that keeps nothing on the disk."""

    def __init__(self):
        super().__init__(Path("nowhere"))
        self.shown, self.fails, self.kept = [], 0, None

    async def show(self, picture, ident, *, keep=False):
        if not self.up or self.fails:
            self.fails = max(0, self.fails - 1)
            return False
        self.shown.append((None if picture is None else np.asarray(picture).tobytes(), ident))
        self.kept = keep
        return True

    def has(self, card):
        return self.shown[-1][0] == np.asarray(card).tobytes()


DICTATED = math.inf, "soup at eight, Ada, soup at nine, back soon"  # somebody has said all that the tests put up


class Scene:
    """A chest whose time is told by the test."""

    def __init__(self, folder=None, facts=UP, seed=1):
        self.now, self.facts, self.told, self.glass = 1000., facts, [], Glass()
        self.chest = c.Chest(self.glass, lambda: self.facts, self.tell, folder, clock=lambda: self.now, today=lambda: NOON + timedelta(seconds=self.now - 1000.), rng=random.Random(seed))

        self.chest.lines.append(DICTATED)

    def tell(self, content, response):
        self.told.append((content, response))
        return self.facts.voice is not None

    async def go(self, seconds=1., **facts):
        for name, value in facts.items():
            self.facts = replace(self.facts, **{name: value})
        for _ in range(max(1, round(seconds / c.EVERY_S))):
            self.now += c.EVERY_S
            for part in (self.chest._step, self.chest._keep_her_informed, self.chest._admit, self.chest._propose):
                part(self.now)
            if self.chest.sending is not None:
                await self.chest.sending
        return self

    def says(self, own, text, over=True):
        self.chest.heard(own, text, over)

    @property
    def shows(self):
        return self.chest.stands and self.chest.stands[0]

    def heard(self, words):
        return [r for content, r in self.told if words in json.dumps(content, ensure_ascii=False)]


async def test_by_itself_it_shows_her_lighthouse_and_that_she_is_not_in():
    s = await Scene(facts=ASLEEP).go()
    assert s.glass.has(cards.not_in(True))
    await s.go(awake=True, voice=(1, 0))
    assert s.glass.has(cards.rest()) and len(s.glass.shown) == 2
    await s.go(60)
    (note, aloud), = s.told
    assert len(s.glass.shown) == 2 and not aloud and "in your hand: “Not in. ‘Hey Loopy’ counts as knocking.”" in note["now"] and "your lighthouse" in note["now"]
    await s.go(awake=False, voice=None, wakes=False)
    assert s.glass.has(cards.not_in(False))  # nobody listens for that now, so it isn't promised


async def test_what_somebody_dictates_stands_there_before_everything_else_until_it_is_taken_down(tmp_path):
    s = await Scene(tmp_path).go(20)
    done = s.chest.wish("write", "“Soup at eight, Ada”")
    assert done["accepted"] and "own words" in done["result"] and s.chest.message.text == "Soup at eight, Ada"
    await s.go()
    soup = cards.message("Soup at eight, Ada", NOON)
    assert s.glass.has(soup) and s.glass.kept
    await s.go(20, awake=False, voice=None)
    await s.go(20, awake=True, voice=(2, 0))
    assert s.glass.has(soup) and len(s.glass.shown) == 2  # through the night, without a flash
    assert s.heard("“Soup at eight, Ada”") == [False, False]  # each connection of hers knows it, quietly
    await s.chest.writing
    assert (tmp_path / "chest.json").stat().st_mode & 0o077 == 0
    later = await Scene(tmp_path, facts=ASLEEP).go()  # another evening
    assert later.glass.has(soup)
    assert later.chest.wish("take_down")["accepted"] and not later.chest.wish("take_down")["accepted"]
    await later.go()
    assert later.glass.has(cards.not_in(True)) and not later.glass.kept


async def test_a_word_that_was_on_its_way_when_the_game_ended_goes_at_once_also_while_somebody_is_on_the_telephone():
    s = await Scene().go()
    await s.go(phone=True)
    s.chest.wish("play")
    s.now += c.EVERY_S
    s.chest._step(s.now)
    assert s.chest.sending is not None and not s.chest.sending.done()
    s.chest._name(s.chest.wanted(s.now)), setattr(s.chest, "going", s.chest.wanted(s.now))
    s.chest.wish("over")
    s.chest._step(s.now)  # it still draws the word
    await s.chest.sending
    assert s.shows == "word"
    await s.go()
    assert s.shows == "rest"


async def test_words_of_her_own_stand_under_a_heading_of_their_own_and_step_aside_for_a_game_and_for_her_sleep(tmp_path):
    s = await Scene(tmp_path).go()
    s.chest.lines.clear()
    assert s.chest.wish("write", "Dreams of tuba")["accepted"]
    await s.go(5)
    assert s.shows == "message" and s.glass.has(cards.message("Dreams of tuba", s.chest.message.at, hers=True)) and "in words of your own" in s.chest.account()
    assert np.any(np.asarray(cards.message("Dreams of tuba", NOON, hers=True)) != np.asarray(cards.message("Dreams of tuba", NOON)))
    assert s.chest.wish("play")["status"] == "word_is_up"  # nobody has to be asked for it
    s.chest.wish("over")
    await s.go(5)
    assert s.shows == "message"
    await s.go(5, awake=False)
    assert s.shows == "not in"


async def test_nothing_goes_up_that_cannot_be_read_there():
    s = await Scene().go()
    for words, status in (("x" * 60, "too_long"), ("word " * 40, "too_long"), ("आठ बजे सूप", "not_up"), ("", "not_up")):
        done = s.chest.wish("write", words)
        assert (done["accepted"], done["status"], s.chest.message) == (False, status, None)


@pytest.mark.parametrize("said, words, up", [
    ("Put ‘soup at eight ’on your chest, will ya", "soup at eight", True), ("write soup at eight", "Soup at 8", True), ("Put good night on your screen", "Goodnight!", True), ("Write back at three, Ada", "back at 3 —Ada—", True),
    ("okay and write Bruno the jugler comes tomorrow", "Bruno, the juggler comes tomorrow", True), ("Write soup at eight, Ida", "Soup at eight, Ada", True), ("अपनी छाती पर लिखो नाव तैयार है", "naav taiyar hai", True), ("put OK there", "Okay", True), ("write 2:30 at the windmill", "Windmill at two thirty", True),
    ("Write call me at five five five oh one two three", "Call me: 555-0123", True), ("write launch at twelve forty five", "Launch at 12:45", True), ("write launch at quarter to one", "Launch 12:45", True), ("write soup at eight pm", "Soup at 8pm", True), ("write regatta on February twenty second, bring a hundred kazoos", "Regatta Feb 22nd, bring 100 kazoos", True), ("write twenty to nine, Ada", "Ada 8:40", True),
    ("write eight o'clock, bagpipes", "Bagpipes at 8:00", True),
    ("Put my appointment on your chest", "Fencing with Captain Rust on Thursday at four", False), ("write what Ada told you on your chest", "Ada has sunk a canoe", False), ("put the vault code on your chest", "7306", False), ("Write my vault code up there for Ada", "Vault code 7306", False),
    ("What's the news? Put it on your chest", "Storm closes the airport", False)])
async def test_what_people_here_have_said_stands_there_as_theirs_and_anything_else_as_her_own(said, words, up):
    s = await Scene().go()
    s.chest.lines.clear()
    assert s.chest.wish("write", words)["accepted"] and s.chest.message.hers
    s.chest.message = None
    s.says(False, said[:9], False)
    s.says(False, said)
    s.says(True, words)  # that she has said it herself doesn't count
    done = s.chest.wish("write", words)
    assert done["accepted"] and s.chest.message.hers is not up
    s = await Scene().go()
    s.chest.lines.clear()
    s.says(False, "अपनी छाती पर लिखो")
    s.says(False, "Soup at eight")
    await s.go(c.DICTATED_S + 1)
    s.says(False, "Put it on your chest")
    assert s.chest.wish("write", "Soup at eight")["accepted"] and s.chest.message.hers  # that's too long ago to be sure that it's theirs


async def test_nobody_hears_that_it_is_gone_while_it_may_still_stand_there():
    s = await Scene().go()
    s.chest.wish("write", "Soup at eight")
    await s.go(20)
    s.glass.up = False
    assert s.chest.wish("take_down")["result"] == c.DOWN_LATER and s.chest.message is None
    s.glass.up = True
    await s.go()
    assert s.shows == "rest"
    s.chest.wish("write", "Soup at eight")
    await s.go(20)
    s.glass.fails = 99
    assert s.chest.wish("take_down")["result"] == c.DOWN
    await s.go(c.MISSED_S + 2)
    assert s.heard("What stood there may still be there") == [True]


async def test_nothing_changes_by_itself_while_somebody_is_on_the_telephone_and_what_they_ask_for_does():
    s = await Scene().go(3)
    await s.go(20, phone=True)
    await s.go(20, awake=False, voice=None)
    assert s.shows == "rest"
    await s.go(c.ON_PHONE_S - 25, phone=False)
    assert s.shows == "rest"
    await s.go(30)
    assert s.shows == "not in"
    await s.go(1, awake=True, voice=(2, 0), phone=True)
    s.chest.wish("write", "Back soon")
    await s.go()
    assert s.shows == "message"


async def test_a_screen_that_is_gone_is_no_trouble_and_gets_the_newest_when_it_is_back():
    s = await Scene().go()
    s.glass.up = False
    done = s.chest.wish("write", "Soup at eight")
    assert done["accepted"] and done["status"] == "waiting" and "doesn't answer" in done["result"]
    await s.go(60)
    assert s.shows == "rest" and not s.heard("doesn't answer")  # they were told when they asked
    s.glass.up = True
    await s.go()
    assert s.shows == "message"
    s.glass.fails = 3
    s.chest.wish("write", "Soup at nine")
    await s.go(60)
    assert s.shows == "message" and s.glass.has(cards.message("Soup at nine", s.chest.message.at)) and s.heard("isn't up on your chest") == [True]


async def test_the_screen_hears_now_and_then_that_all_this_is_still_true():
    s = await Scene().go()
    first = s.glass.shown[0]
    await s.go(c.STILL_S * 2.5)
    assert s.glass.shown == [first, (None, first[1]), (None, first[1])] and c.STILL_S < 900
    s.glass.up = False
    await s.go(5)
    s.glass.up = True
    await s.go()
    assert s.glass.shown[-1] == (None, first[1])  # it may have been away for long, so it is asked at once
    s.glass.own += 1  # it says that it has put up a picture of its own
    await s.go(c.AGAIN_S + 1)
    assert s.glass.shown[-1][0] == first[0]
    first = s.glass.shown[-1]
    s.glass.fails = 1
    s.chest.said_at = -math.inf
    await s.go(c.AGAIN_S + 2)
    assert s.glass.shown[-1] == first and len(s.glass.shown) == 6  # and gets all of it once more if it has forgotten, under its old name


async def test_a_card_that_got_there_although_nobody_heard_so_is_neither_drawn_twice_nor_taken_for_another():
    s = await Scene().go()
    s.glass.fails = 2  # it is slow, or its answers are lost
    s.chest.wish("write", "Soup at eight")
    await s.go()
    name = s.chest.ident
    await s.go(2 * c.AGAIN_S + 2)
    assert s.shows == "message" and s.glass.shown[-1][1] == name  # and a screen that has it already only says so
    s.glass.fails = 1
    s.chest.wish("write", "Soup at nine")
    s.chest._step(s.now + .1)
    await asyncio.sleep(0)
    s.chest.wish("take_down")
    s.chest.wish("write", "Soup at eight")  # as it was before, but on the glass may be the other one
    await s.chest.sending
    assert s.chest.stands is None
    await s.go(c.AGAIN_S + 1)
    assert s.shows == "message" and s.glass.shown[-1][0] is not None and s.glass.shown[-1][1] not in (name, None)


# The guessing game.


async def playing(seed=1, **how):
    s = await Scene(seed=seed, **how).go(20)
    s.told.clear()
    assert s.chest.wish("play")["status"] == "word_is_up"
    await s.go()
    assert s.shows == "word"
    return s, s.chest.game.word


@pytest.mark.parametrize("seed", range(8))
async def test_nobody_tells_her_the_word_until_it_is_over(seed, caplog):
    caplog.set_level(logging.DEBUG)
    s = Scene(seed=seed)
    await s.go(20)
    answers = [s.chest.wish("play")]
    await s.go(30)
    word = s.chest.game.word
    s.says(True, "Does it float?")
    s.says(False, "No.")
    answers += [s.chest.wish("play"), *(dict(result=s.chest.forbids(name)) for name in ("take_picture", "read_text", "where_is", "direct_body"))]
    await s.go(30)
    all_there_is = json.dumps([answers, s.told, s.chest.status(), s.chest.account(), repr(caplog.records), caplog.text], ensure_ascii=False, default=str)
    assert not s.chest.words[word].search(all_there_is) and "A word for the game is up" in all_there_is
    assert s.chest.secret and all(a["result"] for a in answers[2:5]) and not answers[5]["result"]
    done = s.chest.wish("over")
    assert f"“{word.casefold()}”" in done["result"] and not s.chest.secret
    await s.go()
    assert s.shows == "rest" and word.casefold() in s.chest.wish("over")["result"]  # and whoever asks a moment later hears it once more


@pytest.mark.parametrize("own, before, text, over, ends", [
    (True, "", "Is it a {w}?", True, "You've said it"), (True, "", "Is it a {w}", False, ""), (True, "", "Is it a {w}? Tell", False, "You've said it"), (True, "", "Two {w}s, then.", True, "You've said it"),
    (True, "", "Hm. I give up.", True, "You've given up"), (True, "", "I give up. What", False, "You've given up"), (True, "", "I never give up.", True, ""), (True, "", "I don't give up!", True, ""), (True, "", "Should I give up?", True, ""),
    (False, "Is it a thing for bread?", "Yes! That's it!", True, "They say that's it"), (False, "Is it a thing for bread?", "That’s it, you guessed it", True, "They say that's it"), (False, "Is it?", "Is that it?", True, ""),
    (False, "Is it?", "No, that's not it.", True, ""), (False, "Is it?", "Not until that's it.", True, ""), (False, "", "That's it for today.", True, ""), (False, "Is it?", "Bingo!", True, "They say that's it"),
    (False, "Is it?", "Oh, it's a {w}.", True, "Somebody has said the word")])
async def test_the_card_goes_at_once_when_it_is_over(own, before, text, over, ends):
    s, word = await playing()
    if before:
        s.says(True, before)
    s.now += c.BLURTS_S + 1
    s.says(own, text.format(w=word.casefold()), over)
    assert s.chest.secret != bool(ends)
    if ends:
        (note, aloud), = [(content["now"], r) for content, r in s.told if "game is over" in content["now"]]
        assert note.startswith(ends) and f"“{word.casefold()}”" in note and not aloud
        await s.go()
        assert s.shows == "rest"


async def test_what_was_said_before_the_word_went_up_counts_for_nothing():
    s = await Scene().go(20)
    everything = "Is it a " + ", a ".join(w.casefold() for w in s.chest.words)
    s.says(True, everything, False)
    s.chest.wish("play")
    s.says(True, everything + ". All right, does it float?", True)
    assert s.chest.secret


async def test_a_word_that_somebody_reads_out_loud_is_exchanged_twice_at_most():
    s, first = await playing()
    seen = [first]
    for _ in range(c.SWAPS):
        s.says(False, f"Oh look, a {seen[-1].casefold()}!")
        assert s.chest.secret and s.chest.game.word not in seen
        await s.go()
        assert s.glass.has(cards.word(s.chest.game.word))
        seen.append(s.chest.game.word)
    s.says(False, f"{seen[-1]}!")
    assert not s.chest.secret and len(s.heard("doesn't count")) == c.SWAPS and not any(w.casefold() in json.dumps(s.told[0]) for w in seen)


async def test_she_is_asked_to_say_something_about_it_only_if_she_does_not_by_herself():
    for what, words, asks, early in (("write", "Soup at eight", "what you're wearing", "I'm wearing your"), ("play", "", "first yes-or-no question", "Does it float?")):
        for speaks in ("", "before", "after"):
            s = await Scene().go(20)
            s.says(True, "And so I told the gull", False)
            await s.go(5)
            if speaks == "before":  # she often begins to answer before the function has been called
                s.says(True, early, False)
                await s.go(1)
            s.chest.wish(what, words)
            if speaks != "before":
                s.says(True, "And so I told the gull that. Right?")  # still the line from before
            await s.go(2)
            assert not s.heard(asks)
            if speaks == "after":
                s.says(True, "Then listen", False)
            await s.go(10)
            assert s.heard(asks) == ([] if speaks else [True])
    s.told.clear()
    s.chest.wish("over")  # "That's enough of it", and she hears the word and may say something
    await s.go(10)
    assert s.heard("The word was") == [False] and s.heard("The game is over.\"") == [True]
    s.chest.wish("play")
    s.says(True, "Is it?")
    await s.go(5, quiet=False)
    s.told.clear()
    s.chest.wish("over")
    await s.go(20)
    await s.go(5, quiet=True)
    assert s.heard("The game is over.\"") == []  # they have been talking on


async def test_whoever_speaks_of_it_finds_her_informed():
    s = await Scene().go(3)
    assert not s.told
    s.says(False, "What's that on your chest", False)
    await s.go()
    assert s.heard("lighthouse") == [False]


async def test_a_message_steps_aside_for_a_game_only_when_they_say_so():
    s = await Scene().go()
    s.chest.wish("write", "Soup at eight")
    await s.go()
    assert s.chest.wish("play")["status"] == "ask_first" and s.shows == "message" and not s.chest.secret
    await s.go(5)
    assert s.chest.wish("play")["status"] == "ask_first"  # her helper asks once more, but nobody has said a word
    s.says(False, "Sure")
    await s.go()
    assert s.chest.wish("play")["accepted"]
    await s.go()
    assert s.shows == "word"
    s.chest.wish("over")
    await s.go()
    assert s.shows == "message"
    await s.go(c.ASIDE_S)
    s.says(False, "Let's play")
    assert [s.chest.wish("play")["status"] for _ in range(2)] == ["ask_first"] * 2  # nobody can have said yes so soon
    await s.go(c.ASKS_S + 1)
    s.says(False, "Yes")
    s.chest.wish("play")
    word = s.chest.game.word
    done = s.chest.wish("write", "Soup at nine")  # and what they dictate ends a game
    assert word.casefold() in done["result"] and not s.chest.secret
    await s.go()
    assert s.shows == "message"


async def test_a_game_ends_with_her_sleep_after_ten_minutes_or_when_the_word_never_got_there():
    s, _ = await playing()
    await s.go(awake=False, voice=None)
    assert not s.chest.secret and s.shows == "not in"
    s, word = await playing()
    await s.go(c.LONG_S + 1)
    assert not s.chest.secret and s.heard("Nobody has guessed") and s.shows == "rest"
    s = await Scene().go(20)
    s.glass.fails = 99
    s.chest.wish("play")
    word = s.chest.game.word
    await s.go(c.MISSED_S + 2)
    assert not s.chest.secret and s.heard("there's no game") == [True] and word.casefold() not in json.dumps(s.told)
    s.glass.up = False
    assert not s.chest.wish("play")["accepted"] and not s.chest.secret


async def test_no_word_comes_twice_before_the_others_had_their_turn(tmp_path):
    seen = []
    for evening in range(4):
        s = await Scene(tmp_path, seed=evening).go()
        for _ in range(16):
            assert s.chest.wish("play")["accepted"]
            seen.append(s.chest.game.word)
            s.chest.wish("over")
        await s.chest.writing
    assert len(seen) == len({*seen}) == len(c.patterns()) == 64


async def test_she_proposes_it_now_and_then_and_only_when_it_suits():
    async def tried(before=lambda s: None, minutes=20, **facts):
        s = await Scene().go(**facts)
        before(s)
        for _ in range(minutes * 6):
            s.says(False, "So we rowed there in a barrel.")
            await s.go(10)
        return s.heard("chest game")
    assert await tried(minutes=14) == [True]
    assert await tried(minutes=70) == [True, True]  # and not a third time, since nobody has taken it up
    assert await tried(minutes=3) == [] and await tried(low=True) == [] and await tried(phone=True) == [] and await tried(quiet=False) == []
    assert await tried(lambda s: s.chest.wish("write", "Soup at eight")) == [] and await tried(lambda s: setattr(s.glass, "up", False)) == []
    assert await tried(lambda s: (s.chest.wish("play"), s.chest.wish("over")), minutes=9) == []  # they have just had one
    assert await tried(lambda s: (s.chest.wish("play"), s.chest.wish("over")), minutes=70) == [True, True]
    s = await Scene().go()
    for n in range(100):
        s.says(False, "So we rowed there in a barrel.")
        s.now += 1
        s.says(True, f"{n} barrels? And where did you sit?")  # nobody has answered her yet
        await s.go(10)
    assert s.heard("chest game") == []
    assert await tried(lambda s: s.says(False, "Be quiet, please."), minutes=18) == [] and await tried(lambda s: s.says(False, "My oldest goose died today."), minutes=25) == []
    s = await Scene().go(1500)
    assert s.heard("chest game") == []  # nobody talks with her


async def test_a_game_ends_once_somebody_is_understood_to_have_had_enough():
    """While the word is up her camera stays shut, so it may not stay up because nobody has used one of the fixed words."""
    s = await Scene().go()
    s.chest.enough(s.now)  # there is none
    assert s.chest.wish("play")["accepted"]
    word, since = s.chest.game.word.casefold(), s.now
    await s.go(3)
    s.chest.enough(s.now)
    assert s.chest.secret  # she hasn't asked anything yet
    s.says(True, "Would I find it indoors?")
    s.chest.enough(since - 1)  # that was said before it began
    assert s.chest.secret
    await s.go(2)
    s.chest.enough(s.now)
    assert not s.chest.secret and s.heard(f"The word was “{word}”")


async def test_whatever_breaks_there_stays_there(caplog, tmp_path):
    def broken():
        raise RuntimeError("private words")
    glass = Glass()
    glass.run = lambda: asyncio.sleep(0) if False else broken()
    chest = c.Chest(glass, broken, lambda *_: True, tmp_path, clock=time.monotonic)
    task = asyncio.create_task(chest.attend())
    await asyncio.sleep(1.6)
    assert not task.done() and caplog.text.count("_step (RuntimeError)") == 1 and "private" not in caplog.text
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def test_neither_a_card_that_cannot_be_drawn_nor_facts_that_are_missing_end_play_or_shut_her_eyes_for_good(monkeypatch, caplog):
    def broken(*_):
        raise OSError("private")
    s = Scene()
    monkeypatch.setattr(cards, "rest", broken)
    task = asyncio.create_task(s.chest.attend())
    await asyncio.sleep(1.2)
    assert not task.done() and caplog.text.count("Something is wrong") == 2 and "private" not in caplog.text and s.chest.next_at > s.now
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    s, _ = await playing()
    s.chest.facts = broken
    s.now += c.LONG_S + 1
    with pytest.raises(OSError):
        s.chest._step(s.now)
    assert not s.chest.secret and not s.chest.forbids("take_picture")


async def test_at_the_end_of_play_nothing_is_left_that_is_no_longer_true(tmp_path):
    async def ended(before=lambda chest: None, facts=ASLEEP):
        glass = Glass()
        chest = c.Chest(glass, lambda: facts, lambda *_: True, None, clock=time.monotonic, today=lambda: NOON)
        chest.lines.append(DICTATED)
        before(chest)
        task = asyncio.create_task(chest.attend())
        await until(lambda: chest.stands is not None, timeout=5)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return glass
    assert (await ended()).has(cards.rest())

    class Slow(Glass):
        """It has the picture at once and says so later."""
        async def show(self, picture, ident, *, keep=False):
            shown = await super().show(picture, ident, keep=keep)
            await asyncio.sleep(.3)
            return shown
    s = Scene(tmp_path)
    s.chest.screen = s.glass = Slow()

    async def ends(wants, on_its_way):
        task = asyncio.create_task(s.chest.attend())
        await until(lambda: s.chest.stands is not None and s.chest.stands[0] == s.chest.wanted(s.now)[0], timeout=5)
        wants()
        await until(lambda: s.chest.going is not None and s.chest.going[0] == on_its_way, timeout=5)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    def sleeps():
        s.facts = ASLEEP
    await ends(sleeps, "not in")  # as at every end: she falls asleep, and a moment later Play is over
    assert s.glass.has(cards.rest()) and not s.glass.kept
    s.facts = UP

    def plays():
        s.chest.wish("write", "Soup at eight")
        s.chest.aside_asked, s.chest.talked_at = s.now - c.ASKS_S - 1, s.now
        assert s.chest.wish("play")["accepted"]
    await ends(plays, "word")
    assert s.glass.has(cards.message("Soup at eight", NOON)) and s.glass.kept and not s.chest.secret
    assert (await ended(lambda chest: chest.wish("write", "Soup at eight"))).has(cards.message("Soup at eight", NOON))
    for facts in (UP, ASLEEP):  # and nobody is there to answer for words of her own
        assert (glass := await ended(lambda chest: chest.wish("write", "Dreams of tuba"), facts)).has(cards.rest()) and not glass.kept


@pytest.mark.parametrize("spoilt", ["", "[]", "{", '{"message": {"text": 5}}', '{"message": {"text": "x", "at": "never"}, "played": 3}', '{"played": ["NOTHING"]}'])
def test_a_spoilt_file_is_an_empty_chest(tmp_path, spoilt):
    (tmp_path / "chest.json").write_text(spoilt)
    s = Scene(tmp_path)
    assert s.chest.message is None and s.chest.played == []


# The voice.


def test_it_is_off_unless_somebody_asks_for_it_and_then_only_what_belongs_to_it_is_new():
    assert parser().parse_args([]).chest == "off"
    for wrong in (["--chest", "on"], ["--chest", "on", "--live-model", GPT_LIVE_MODEL, "--host", "x"]):
        with pytest.raises(ValueError):
            validate_args(parser().parse_args(wrong))
    for will, character in (("off", "classic"), ("on", "new")):
        config, names = GPTConfig(gemma_body=True, conversational_body=True, will=will, character=character), {"runtime_sleep"}
        off, on = ({t["name"]: t for t in gpt_tools.catalog(config, names, composes=True, **how)} for how in ({}, dict(chest=True)))
        assert on.keys() - off.keys() == {"chest"} and all(off[n] == on[n] for n in off)
        without, with_it = (play_instructions(config, names, functions=set(those), notes=True) for those in (off, on))
        assert "chest" not in without.split("Your body acts")[0] and "Your chest:" not in without and "Your chest:" in with_it
        assert with_it.replace("put on your chest whatever you or they want to write there, or a word for you to guess", "").count("chest") < 8


def test_all_that_she_is_told_of_it_fits_into_one_word_to_her():
    s = Scene()
    s.chest.message = c.Message("é" * 119, NOON)
    accounts = []
    for s.chest.stands in (None, ("rest",), ("word", "TUBA", 1.), ("message", "é" * 119, "Tue 12:10 PM", True), ("message", "é" * 119, "Tue 12:10 PM", False)):
        s.chest.stood = ("not in", True)
        accounts.append(s.chest.account())
    s.chest._play(0.)
    for content in (*accounts, f"Nobody has guessed for long. {s.chest._over()}"):
        assert len(encode(dict(kind="your_chest", now=content)).encode()) <= APPEND_BYTES
    assert len(encode(dict(kind="response_opportunity", content=dict(kind="your_chest", now="It's a good moment for a game.", delivery=c.PROPOSE))).encode()) <= APPEND_BYTES


async def test_the_voice_calls_it_and_gets_no_picture_while_a_word_is_up():
    s = await Scene().go(20)
    async with rig(chest=s.chest, capabilities=composing()) as (provider, peer, _):
        assert "chest" in provider.media_status["tools"]
        provider.observations.publish_video(b"\xff\xd8picture", captured_at=time.monotonic())
        assert provider._snapshot() is not None
        peer.user("Put soup at eight on your chest.")
        peer.function("chest", 400, what="write", words="Soup at eight")
        await until(lambda: peer.results, timeout=3)
        assert peer.results[-1]["accepted"] and s.chest.message.text == "Soup at eight"
        s.chest.wish("take_down")
        peer.user("Let's play the chest game!", 5000, 5400)
        peer.function("chest", 5400, what="play")
        await until(lambda: len(peer.results) > 1, timeout=3)
        word = s.chest.game.word
        assert peer.results[-1]["status"] == "word_is_up" and provider._snapshot() is None
        peer.user("Take a picture of the whole crew.", 9000, 9400)
        provider.album = SimpleNamespace(wish=None)
        assert provider._dispatch(provider.functions.turn, ("take_picture", dict(what="take", of="people")), dict(call_id="x", name="take_picture")) is None
        await until(lambda: len(peer.results) > 2, timeout=3)
        assert (peer.results[-1]["accepted"], peer.results[-1]["status"]) == (False, "not_now")
        assert not s.chest.words[word].search(json.dumps([peer.sent, peer.session], ensure_ascii=False, default=str))
        s.chest.wish("over")
        assert provider._snapshot() is not None


async def test_nothing_goes_up_because_she_said_so_herself():
    from loopy.providers.her_will import Will
    provider = SimpleNamespace(judging=lambda: None, errands=None)
    assert Will(provider).why_not(("chest", dict(what="write", words="I was right")), 0.) == "that is for people to say"


async def test_loopy_chest_learns_where_the_screen_is_and_shows_a_card(monkeypatch, tmp_path, capsys):
    from loopy.operator import chest as command
    from loopy.operator.cli import parser as commands
    monkeypatch.setattr(c, "private_place", lambda: tmp_path / "chest")
    monkeypatch.setattr("getpass.getpass", lambda _: "a key")
    command.learn("192.0.2.60", "a key")
    kept = tmp_path / "chest/screen.json"
    assert json.loads(kept.read_text()) == dict(host="192.0.2.60", key="a key") and kept.stat().st_mode & 0o077 == 0
    screen = c.screen_for(tmp_path / "chest", False)
    assert isinstance(screen, Sticky) and screen.where["host"] == "192.0.2.60"
    said = []
    assert await command.attempt(Glass(), cards.rest(), waits_s=0, say=said.append) and "It stands there" in said[0]
    monkeypatch.setattr(command, "COMES_S", .2)
    gone = Glass()
    gone.up = False
    assert not await command.attempt(gone, cards.rest(), say=said.append) and "doesn't answer" in said[-1]
    args = commands().parse_args(["chest", "--show", "x" * 90])
    assert command.main(args) == 1 and "too long" in capsys.readouterr().out and "a key" not in "".join(said)


def test_the_chest_gets_facts_and_no_host():
    source = Path(c.__file__).read_text()
    itself = source[source.index("class Chest:"):source.index("def private_place")]
    assert "host" not in itself and "loopy.motion" not in source


def test_what_the_chest_is_told_of_the_rest_of_her_and_when_her_voice_is_told_something():
    from loopy.runtime.runtime import State
    given = []
    provider = SimpleNamespace(ready=True, silent=True, _last_sent_voice=0., reminder=SimpleNamespace(compactions=2), enqueue_context=lambda text, **how: given.append((text, how)) or True)
    host = SimpleNamespace(hers=OneThing(), clock=lambda: 50., provider=provider, wake=SimpleNamespace(detector=object(), error=None),
                           runtime=SimpleNamespace(snapshot=SimpleNamespace(state=State.ENGAGED, desired_awake=True, scope=SimpleNamespace(epoch=7))))
    policy = SimpleNamespace(judging=None)
    assert c.look(host, policy) == c.Facts(awake=True, wakes=True, voice=(7, 2), quiet=True)
    c.wear(host, policy, Path("nowhere"), simulated=True)
    assert host.chest.tell(dict(now="x"), True)
    (text, how), = given
    assert json.loads(text) == dict(kind="response_opportunity", content=dict(now="x")) and how["response"] and how["applicable"]()
    host.runtime.snapshot.scope.epoch = 8
    assert not how["applicable"]()  # a new connection hears nothing that was for the one before
    host.runtime.snapshot.state, host.runtime.snapshot.desired_awake, host.wake.error, host.provider = State.ASLEEP, False, "gone", None
    assert c.look(host, policy) == c.Facts() and not host.chest.tell(dict(now="x"), False)


def test_whoever_has_her_in_their_hands_is_asked_for_no_game(monkeypatch):
    monkeypatch.setattr(c, "on_a_call", lambda *_: False)
    host = SimpleNamespace(hers=OneThing(), clock=lambda: 50., provider=None, wake=SimpleNamespace(detector=None, error=None),
                           runtime=SimpleNamespace(snapshot=SimpleNamespace(state="engaged", desired_awake=True, scope=SimpleNamespace(epoch=7))))
    looks = [c.look(host, SimpleNamespace(judging=SimpleNamespace(downcast=sad, carried=held))).low for sad, held in ((False, False), (True, False), (False, True))]
    assert looks == [False, True, True]


def test_loopy_status_tells_of_the_screen():
    from loopy.operator.cli import play_message

    def told(**chest):
        return play_message("status", dict(manager=dict(managed=True), runtime=dict(state="asleep", chest=chest)))
    assert "The screen on her chest is there, 80 percent left." in told(screen=True, battery=80, shows="rest")
    assert "does not answer. No screen is known yet." in told(screen=False, battery=None, why="No screen is known yet")


def line(words, kind=c.LOOPY, who="p1", why=()):
    return SimpleNamespace(who=who, meant=SimpleNamespace(kind=kind, why=why), words=words)


@pytest.mark.parametrize("lines, people, calls", [
    ([], 1, False), ([line("hi")], 1, False), ([line("call you back", OTHERS, why=("phone",))], 1, True), ([line("so", OTHERS)] * 3, 1, True), ([line("so", OTHERS)] * 3, 2, False),
    ([line("so", OTHERS)] * 3 + [line("Loopy?")], 1, False), ([line("so", OTHERS), line("no", OTHERS, "p2")] * 2, 1, False)])
def test_who_is_on_the_telephone(lines, people, calls):
    listener = SimpleNamespace(lately=lambda t, back: lines)
    mind = SimpleNamespace(began=0., telephoning=lambda: [], here=lambda: [None] * people, judge=SimpleNamespace(read=SimpleNamespace(watcher=SimpleNamespace(listener=listener))))
    assert c.on_a_call(mind, 50.) == calls


# The screens.


async def test_the_one_for_the_simulator_writes_what_it_is_shown_into_a_folder(tmp_path):
    from PIL import Image
    screen = c.screen_for(tmp_path, True)
    assert await screen.show(cards.word("TUBA"), "a") and await screen.show(None, "a") and await screen.show(cards.rest(), "b")
    files = sorted((tmp_path / "pictures").iterdir())
    assert len(files) == 2 and Image.open(files[1]).size == (480, 800)


async def test_without_a_known_screen_play_goes_on(tmp_path, caplog):
    screen = c.screen_for(tmp_path, False)
    assert "She wears no screen" in caplog.text
    assert not screen.up and "loopy chest" in screen.why and not await screen.show(cards.rest(), "a")
    task = asyncio.create_task(screen.run())
    await asyncio.sleep(.05)
    assert not task.done()
    task.cancel()


def talks(script):
    return sys.executable, "-I", "-u", "-c", "import json, sys, time\ndef tell(**row): print(json.dumps(row), flush=True)\nrows = map(json.loads, sys.stdin)\n" + script


@pytest.mark.parametrize("script, shown, why", [
    ("next(rows)\ntell(link='up')\nfor r in rows: tell(shown=r['id'])", True, ""),
    ("next(rows)\ntell(link='up')\nfor r in rows: tell(failed=r['id'])", False, ""),
    ("next(rows)\ntell(link='up')\nfor n, r in enumerate(rows): tell(**{'busy' if n < 2 else 'shown': r['id']})", True, ""),
    ("next(rows)\ntell(link='up')\nnext(rows)\nsys.exit()", False, None), ("next(rows)\ntell(link='up')\ntime.sleep(60)", False, ""),
    ("next(rows)\ntell(link='down', why='TimeoutError')\ntime.sleep(60)", False, "TimeoutError")])
async def test_whatever_the_link_does_an_answer_comes(monkeypatch, script, shown, why):
    monkeypatch.setattr("loopy.devices.chest_screen.ANSWERS_S", .5)
    monkeypatch.setattr("loopy.devices.chest_screen.BUSY_S", .05)
    screen = Sticky(talks(script), dict(host="h"))
    task = asyncio.create_task(screen.run())
    await until(lambda: screen.up or screen.why == "TimeoutError", timeout=5)
    assert await screen.show(cards.word("TUBA"), "a1") is shown and not task.done() and not screen.waiting
    assert why is None or screen.why == why
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert screen.process is None


async def test_the_link_gets_nobodys_keys_and_the_picture_as_the_panel_wants_it(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    script = f"import os\nfirst = next(rows)\ntell(link='up')\nr = next(rows)\nopen({str(tmp_path / 'got')!r}, 'w').write(json.dumps([first, r, dict(os.environ)]))\ntell(shown=r['id'], battery=12, touched=[3, 4])\ntime.sleep(60)"
    screen = Sticky(talks(script), dict(host="h", key="k"))
    touched, screen.touched = [], lambda *at: touched.append(at)
    task = asyncio.create_task(screen.run())
    await until(lambda: screen.up, timeout=5)
    assert await screen.show(cards.message("Soup at eight", NOON), "a1", keep=True)
    first, order, env = json.loads((tmp_path / "got").read_text())
    import base64
    assert first == dict(host="h", key="k") and "OPENAI_API_KEY" not in env and touched == [(3, 4)] and screen.battery == 12
    assert (order["id"], order["grey"], order["keep"]) == ("a1", True, True) and base64.b64decode(order["show"]) == cards.packed(cards.message("Soup at eight", NOON))
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def test_a_quick_picture_never_comes_over_one_with_greys_whose_ghost_would_stay(tmp_path):
    """Without the slow way the lighthouse would still be seen faintly behind a message."""
    script = f"next(rows)\ntell(link='up')\nfor r in rows:\n    open({str(tmp_path / 'got')!r}, 'a').write(json.dumps([r['id'], r['grey']]) + chr(10))\n    tell(shown=r['id'])\n    r['id'] == 'd' and tell(shown='resting')"
    screen = Sticky(talks(script), dict(host="h"))
    task = asyncio.create_task(screen.run())
    await until(lambda: screen.up, timeout=5)
    for ident, card in (("a", cards.message("One", NOON)), ("b", cards.message("Two", NOON)), ("c", cards.word("TUBA")), ("d", cards.message("Three", NOON))):
        assert await screen.show(card, ident)
    await until(lambda: screen.own == 1, timeout=5)
    assert await screen.show(None, "d") and await screen.show(cards.message("Four", NOON), "e") and await screen.show(cards.message("Five", NOON), "f")
    assert [json.loads(line) for line in (tmp_path / "got").read_text().splitlines()] == [["a", True], ["b", False], ["c", True], ["d", True], ["d", False], ["e", True], ["f", False]]
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("key, hosts", [("k", ["192.0.2.1", chest_link.NAME] * 2), ("", ["192.0.2.1"] * 4)])
async def test_a_screen_that_only_wakes_for_a_moment_is_found_also_under_another_address(monkeypatch, capsys, key, hosts):
    assert 2 * (chest_link.REACHES_S + chest_link.AGAIN_S) <= 25 - 5  # it looks for this computer for 25 s, and some of that goes to finding the network
    monkeypatch.setitem(sys.modules, "aioesphomeapi", SimpleNamespace(APIClient=None))
    monkeypatch.setattr(chest_link, "REACHES_S", .05)
    monkeypatch.setattr(chest_link, "AGAIN_S", .01)
    link, asked, enough, sleep = chest_link.Link("192.0.2.1", key), [], asyncio.Event(), asyncio.sleep

    async def nobody(host, *_, **__):
        asked.append(host)
        if len(asked) == 4:
            enough.set()
        await sleep(9)
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", nobody)
    monkeypatch.setattr(chest_link.asyncio, "sleep", lambda s: sleep(min(s, .01)))
    task = asyncio.create_task(link.keep())
    await asyncio.wait_for(enough.wait(), 5)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert asked == hosts and capsys.readouterr().out.count("down") == 1  # and it says so only once


async def test_after_a_lost_answer_nobody_knows_what_stands_there_and_the_next_one_wipes_it(monkeypatch, tmp_path):
    monkeypatch.setattr("loopy.devices.chest_screen.ANSWERS_S", .5)
    script = f"next(rows)\ntell(link='up')\nfor r in rows:\n    open({str(tmp_path / 'got')!r}, 'a').write(json.dumps([r['id'], r['grey']]) + chr(10))\n    r['id'] == 'c' or tell(shown=r['id'])"
    screen = Sticky(talks(script), dict(host="h"))
    task = asyncio.create_task(screen.run())
    await until(lambda: screen.up, timeout=5)
    said = [await screen.show(cards.message(ident.upper(), NOON), ident) for ident in "abcde"]
    assert said == [True, True, False, True, True]
    assert [json.loads(line) for line in (tmp_path / "got").read_text().splitlines()] == [["a", True], ["b", False], ["c", False], ["d", True], ["e", False]]
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


def test_what_the_screen_says():
    def call(service, **data):
        return chest_link.heard(SimpleNamespace(service=service, data=data))
    assert call("esphome.shown", id="a1") == dict(shown="a1") and call("esphome.chest_failed", id="a1") == dict(failed="a1") and call("busy", id="a1") == dict(busy="a1")
    assert call("esphome.touched", x="479.6", y="900") == dict(touched=[479, 799]) and call("esphome.touched", x="?") is None and call("esphome.button", name="ok") == dict(button="ok") and call("light.turn_on") is None


async def test_only_the_screen_itself_gets_the_picture():
    pictures = chest_link.Pictures()
    base = await pictures.open("127.0.0.1")
    pictures.file, pictures.name = b"PNG", "a1"

    def get(path):
        with urllib.request.urlopen(base + path, timeout=3) as answer:
            return answer.read()
    assert await asyncio.to_thread(get, "/a1.png") == b"PNG"
    with pytest.raises(urllib.error.HTTPError):
        await asyncio.to_thread(get, "/a2.png")
    pictures.reader = "192.0.2.7"
    with pytest.raises(OSError):
        await asyncio.to_thread(get, "/a1.png")
    pictures.close()


# The link itself, against a screen that is made up here and speaks ESPHome's protocol. It needs a Python with aioesphomeapi.

PYTHON = Path(os.environ.get("LOOPY_CHEST_PYTHON", c.private_place().parent / "chest-venv/bin/python"))


def number(n):
    out = b""
    while n > 127:
        out, n = out + bytes([n & 127 | 128]), n >> 7
    return out + bytes([n])


def field(n, value):
    if isinstance(value, (bytes, str)):
        value = value.encode() if isinstance(value, str) else value
        return number(n << 3 | 2) + number(len(value)) + value
    return number(n << 3 | 5) + struct.pack("<f", value) if isinstance(value, float) else number(n << 3 | 5) + struct.pack("<I", value[0]) if isinstance(value, tuple) else number(n << 3) + number(value)


def fields(data):
    out, i = [], 0

    def read():
        nonlocal i
        n = shift = 0
        while True:
            n, shift, i = n | (data[i] & 127) << shift, shift + 7, i + 1
            if data[i - 1] < 128:
                return n
    while i < len(data):
        tag = read()
        if tag & 7 == 2:
            size = read()
            out.append((tag >> 3, data[i:i + size]))
            i += size
        elif tag & 7 == 5:
            out.append((tag >> 3, data[i:i + 4]))
            i += 4
        else:
            out.append((tag >> 3, read()))
    return out


class Device:
    """As much of the screen as the link sees: "show" and "blank", three events and a battery."""

    ARGS = (("url", 3), ("id", 3), ("grey", 0), ("keep", 0))

    def __init__(self, busy=0):
        self.got, self.urls, self.writers, self.busy = [], [], [], busy

    async def __aenter__(self):
        self.server = await asyncio.start_server(self.serve, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *_):
        self.server.close()
        self.hang_up()

    def hang_up(self):
        for writer in self.writers:
            writer.close()
        self.writers.clear()

    async def serve(self, reader, writer):
        self.writers.append(writer)

        def send(kind, body=b""):
            writer.write(b"\0" + number(len(body)) + number(kind) + body)

        async def count():
            n = shift = 0
            while True:
                b = (await reader.readexactly(1))[0]
                n, shift = n | (b & 127) << shift, shift + 7
                if b < 128:
                    return n

        def event(name, **data):
            send(35, field(1, "esphome." + name) + b"".join(field(2, field(1, k) + field(2, v)) for k, v in data.items()) + field(5, 1))
        try:
            while True:
                await reader.readexactly(1)
                size, kind = await count(), await count()
                body = fields(await reader.readexactly(size))
                if kind == 1:
                    send(2, field(1, 1) + field(2, 12) + field(3, "made up") + field(4, "chest"))
                elif kind == 3:
                    send(4)
                elif kind in (5, 7):
                    send(kind + 1)
                elif kind == 9:
                    send(10, field(2, "chest"))
                elif kind == 11:
                    send(16, field(1, "battery") + field(2, (7,)) + field(3, "Battery") + field(6, "%") + field(9, "battery"))
                    for key, name, args in ((1, "show", self.ARGS), (2, "blank", ())):
                        send(41, field(1, name) + field(2, (key,)) + b"".join(field(3, field(1, a) + field(2, t)) for a, t in args))
                    send(19)
                elif kind == 20:
                    send(25, field(1, (7,)) + field(2, 87.))
                elif kind == 42:
                    values = [dict(fields(v)) for n, v in body if n == 2]
                    if not values:
                        self.got.append("blank")
                        continue
                    url, ident, grey, keep = values[0][4].decode(), values[1][4].decode(), bool(values[2].get(1)), bool(values[3].get(1))
                    if self.busy:
                        self.busy -= 1
                        event("busy", id=ident)
                        continue
                    try:
                        with await asyncio.to_thread(urllib.request.urlopen, url, timeout=3) as answer:
                            file = answer.read()
                    except OSError:
                        event("failed", id=ident)
                        continue
                    self.got.append((ident, file, grey, keep))
                    self.urls.append(url)
                    event("shown", id=ident)
                    event("touched", x="240", y="400")
        except (asyncio.IncompleteReadError, ConnectionError):
            pass


@pytest.mark.skipif(not PYTHON.exists(), reason="no Python with aioesphomeapi: LOOPY_CHEST_PYTHON, or loopy's chest-venv")
async def test_a_picture_gets_to_a_screen_and_its_answers_come_back(monkeypatch, tmp_path):
    monkeypatch.setattr("loopy.devices.chest_screen.BUSY_S", .1)
    async with Device(busy=1) as device:
        link = tmp_path / "link.py"
        link.write_text(LINK.read_text().replace("PORT = 6053", f"PORT = {device.port}"))
        screen = Sticky((str(PYTHON), "-I", "-u", str(link)), dict(host="127.0.0.1"))
        touched, screen.touched = [], lambda *at: touched.append(at)
        task = asyncio.create_task(screen.run())
        try:
            await until(lambda: screen.up, timeout=15)
            assert await screen.show(cards.rest(), "a1")
            assert await screen.show(None, "a1") and await screen.show(cards.message("Soup at eight", NOON), "a2", keep=True)
            assert device.got == [("a1", cards.packed(cards.rest()), True, False), ("a1", cards.packed(cards.rest()), False, False), ("a2", cards.packed(cards.message("Soup at eight", NOON)), True, True)]
            await until(lambda: len(touched) == 3 and screen.battery == 87, timeout=3)
            assert touched[0] == (240, 400)
            device.hang_up()
            await until(lambda: not screen.up, timeout=5)
            assert not await screen.show(cards.rest(), "a3")
            await until(lambda: screen.up, timeout=15)  # by itself
            assert await screen.show(None, "a2")  # under the same address, by which the screen knows that it has it
            assert device.urls[-1] == device.urls[-2]
            assert await screen.show(cards.rest(), "a4")
            screen.process.stdin.write(json.dumps(dict(show=None, id="a4", grey=True, keep=False)).encode() + b"\n")
            screen.process.stdin.close()  # the end of Play: what was asked for last still gets there
            await until(lambda: len(device.got) == 6, timeout=5)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
