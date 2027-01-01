"""What she makes of her hat: a small movement first, then at most one remark, and often none."""

import asyncio
import json

import numpy as np
import pytest

from loopy.judgment.facts import Heard, Perceived, Voice
from loopy.judgment.hat import ACTS, AGAIN_S, TELLS, Wardrobe
from loopy.perception.hat import HANDS_S, Hat
from loopy.runtime.hats import ASKS_S
from tests.test_hat_guard import told, wears
from tests.test_live_play import visit
from tests.test_stream_body import bank, virtual  # noqa: F401

OPENS = "I got you a hat, do you want to try it on?"


def notes(p):
    """[(what she was told about the hat, whether she may speak up)]"""
    return [(json.loads(text).get("content", json.loads(text))["what"], meta["response"]) for text, meta in told(p) if '"what"' in text]


def hatted(v, since):
    return [skill for _, skill in v.did(since)]


def test_put_on_after_asking_she_holds_her_head_high_and_then_may_say_one_thing(bank, virtual):  # noqa: F811
    async def run(p, v):
        switch = wears(p)
        await v.say(OPENS)
        await asyncio.sleep(6.)
        since = p.host.clock()
        switch(True)
        await asyncio.sleep(HANDS_S - .1)
        assert not hatted(v, since) and not notes(p)  # nothing before their hands are away
        await asyncio.sleep(3.)
        assert hatted(v, since)[0] == "perk_up", hatted(v, since)
        (what, aloud), = notes(p)
        assert "spoke of it first" in what and aloud
        text, meta = told(p)[-1]
        assert "sensor" not in text and "switch" not in text and meta["applicable"]() and meta["expires_at"] - since < 15
        switch(False)
        assert not meta["applicable"]()  # by now it would be a lie

    virtual(visit(bank, run))


def test_put_on_without_a_word_she_looks_at_them_sideways(bank, virtual):  # noqa: F811
    async def run(p, v):
        switch = wears(p)
        await v.say("The weather is quite nice today.")
        await asyncio.sleep(8.)
        since = p.host.clock()
        switch(True)
        for _ in range(12):  # and nothing cuts that short, such as a first look at whoever is there
            await asyncio.sleep(HANDS_S + .3 if p.doing != "side_eye" else .1)
            assert p.doing == "side_eye"
        assert np.ptp(p.robot.since(since + HANDS_S)[:, 4:6], axis=0).max() > 25  # one ear goes down, as far as the band of a cap leaves it
        await asyncio.sleep(1.5)
        assert hatted(v, since)[0] == "side_eye" and notes(p) == [(TELLS["unasked"][0], True)]

    virtual(visit(bank, run))


@pytest.mark.parametrize("words, skill", [("Oh wow, that hat really suits you!", "wiggle"), ("You look ridiculous in that hat.", "droop")])
def test_what_people_make_of_it_is_answered_once_and_by_the_body_alone(bank, virtual, words, skill):  # noqa: F811
    async def run(p, v):
        switch = wears(p)
        switch(True)
        await asyncio.sleep(HANDS_S + 8.)
        before, since = len(told(p)), p.host.clock()
        await v.say(words)
        await asyncio.sleep(3.)
        assert skill in hatted(v, since), hatted(v, since)
        mine = [r for r in v.mind.log.issued if "hat" in r["note"]]
        await v.say(words)
        await asyncio.sleep(3.)
        assert [r for r in v.mind.log.issued if "hat" in r["note"]] == mine and len(told(p)) == before

    virtual(visit(bank, run))


def test_taken_away_she_lets_her_ears_hang_and_a_game_of_on_and_off_gets_no_second_remark(bank, virtual):  # noqa: F811
    async def run(p, v):
        switch = wears(p)
        switch(True)
        await asyncio.sleep(HANDS_S + 20.)
        since = p.host.clock()
        switch(False)
        await asyncio.sleep(HANDS_S + 3.)
        assert hatted(v, since)[0] == "droop" and notes(p)[-1] == (TELLS["taken"][0], True)
        for on in (True, False, True):
            switch(on)
            await asyncio.sleep(HANDS_S + 8.)
        assert [aloud for _, aloud in notes(p)] == [True, True, False, False, False]

    virtual(visit(bank, run))


def test_a_sleep_that_waited_for_it_is_no_time_to_mourn_it(bank, virtual):  # noqa: F811
    async def run(p, v):
        switch = wears(p)
        switch(True)
        await asyncio.sleep(HANDS_S + 8.)
        since, before = p.host.clock(), len(notes(p))
        p.host.on_tool("runtime_sleep", {}, "c1")
        await asyncio.sleep(5.)
        switch(False)
        await asyncio.sleep(HANDS_S + 4.)
        assert not hatted(v, since) and len(notes(p)) == before

    virtual(visit(bank, run))


def test_told_to_stay_awake_after_all_she_does_not_fall_asleep_in_the_middle_of_a_sentence(bank, virtual):  # noqa: F811
    async def run(p, v):
        wears(p)(True)
        await asyncio.sleep(HANDS_S + 8.)
        await v.say("Don't stay up any longer, go to sleep.")
        await asyncio.sleep(1.3)  # sooner her voice has never asked for it
        p.host.on_tool("runtime_sleep", {}, "c1")
        await asyncio.sleep(5.)
        assert p.host._deferred_sleep and p.host.hats.hat.waited_for  # what was said before does not count
        await v.say("Oh wait, no. Stay awake a little longer.")
        await asyncio.sleep(2.)
        assert not p.host._deferred_sleep and not p.host.hats.hat.waited_for
        await asyncio.sleep(ASKS_S + 5.)
        assert p.host.runtime.snapshot.state == "engaged"

    virtual(visit(bank, run))


def test_one_that_was_on_already_when_she_woke_is_a_quiet_fact(bank, virtual):  # noqa: F811
    async def run(p, v):
        switch = wears(p)
        p.host.hats.hat.__init__()
        since = p.host.clock()
        switch(True)
        await asyncio.sleep(HANDS_S + 3.)
        assert notes(p) == [("It was there already when you woke.", False)]
        assert not [r for r in v.mind.log.issued if "hat" in r["note"] and r["t"] + v.mind.began > since]

    virtual(visit(bank, run))


def scene(*lines, sounds=()):
    voices = [Voice("v1", words, quiet + 1.5, quiet, 0., "p1", "", False) for quiet, words in lines]
    return Perceived(0., "at_home", (.4, .4, .5), (0., 0.), [], list(sounds), voices, [], [], None, False, 0.)


def heard(what, ago):
    return Heard(ago, what, .9, "", 0., "ordinary", False, 0)


def dressed(*lines):
    hat = Hat()
    wardrobe = Wardrobe(hat)
    hat.report(0., False, 1)
    wardrobe(1., scene(), "p1")
    hat.report(100., True, 2)
    return hat, wardrobe


def test_a_laugh_just_after_it_went_on_is_about_the_hat_and_a_later_one_is_not():
    for after, kind in ((6., "mocked"), (40., None)):
        _, wardrobe = dressed()
        assert wardrobe(105., scene(), "p1").skill == "side_eye" and wardrobe.done(105.)
        act = wardrobe(100. + after, scene(sounds=[heard("laughter", .8)]), "p1")
        assert act == (ACTS[kind]("p1") if kind else None)


def test_what_she_could_not_answer_in_time_she_lets_pass():
    hat, wardrobe = dressed()
    assert wardrobe(105., scene(), "p1") and wardrobe(110., scene(), "p1") and wardrobe(130., scene(), "p1") is None
    hat, wardrobe = dressed()
    assert wardrobe(100. + 60., scene(), "p1") is None and not hat.news(200.)
    hat.report(100. + 2 * AGAIN_S, False, 3)
    assert wardrobe(105. + 2 * AGAIN_S, scene(), "").note == "the hat is gone"


def test_words_after_it_went_on_did_not_ask_for_it():
    _, wardrobe = dressed()
    assert wardrobe(105., scene((1., "What a nice hat!")), "p1").note == ACTS["unasked"]("").note
    _, wardrobe = dressed()
    wardrobe(98., scene((.5, "Hold still, I'll put this on you.")), "p1")
    assert wardrobe(105., scene(), "p1").note == ACTS["asked"]("").note


@pytest.mark.parametrize("words, stays", [("No, stay awake!", True), ("I don’t want you to sleep yet.", True), ("I've changed my mind.", True), ("You don't have to sleep.", True),
                                          ("Stay here, I'll take it off.", False), ("Don't sleep with your hat on, silly.", False), ("All right, all right, sleep well.", False)])
def test_what_takes_back_a_sleep_that_waits_for_the_hat(words, stays):
    hat, wardrobe = dressed()
    wardrobe.awake_after_all(200., scene())
    hat.waited_for = True
    wardrobe.awake_after_all(203., scene((.5, words)))
    assert hat.waited_for is not stays
