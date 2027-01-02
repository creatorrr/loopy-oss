"""Somebody sends her to bed by name, or after a good night, and she goes by the words. Whatever is less plain is for the voice and the helper."""
import asyncio
from types import SimpleNamespace

import pytest

from loopy.judgment.orders import says_good_night, to_bed
from loopy.runtime.tools import runtime_tools
from tests.test_gemini_runtime import until
from tests.test_gpt_live import patient_rig
from tests.test_meant_for_the_voice import Mind


@pytest.mark.parametrize("words, how", [
    ("Well then, go to bed, Loopy", "named"), ("Loopy, go to sleep.", "named"), ("All right, robot, no, go on back to bed, Loopy.", "named"), ("Loopy, can you get to bed now, please?", "named"),
    ("You may go to sleep now, Loopy. Night night!", "named"), ("Nighty night. Go to bed.", "night"), ("Off to bed with you, good night", "night"), ("Okay, go to sleep.", "bare"), ("Go to bed now", "bare"),
    ("Good night, Loopy.", ""), ("Sleep well, Loopy.", ""), ("Don't go to sleep, Loopy.", ""), ("Go to bed, Bruno.", ""), ("Go to bed, sailor.", ""), ("Go to bed, Loopy?", ""),
    ("The geese have to go to bed, Loopy.", ""), ("Loopy, let's get back to bed.", ""), ("Loopy, why do you go to bed?", ""), ("Loopy, go to sleep when the tide turns.", ""), ("Did you go to bed in a barrel, Loopy?", ""),
    ("Loopy, tell the geese to go to bed.", ""), ("Go to bed, Loopy, but first be a lighthouse.", ""), ("Now get to bed, she said.", ""), ("Every walrus ought to go to bed, Loopy.", ""), ("", "")])
def test_only_a_whole_line_that_sends_her_to_bed_does(words, how):
    assert to_bed(words) == how


@pytest.mark.parametrize("before, how", [("What a parade. Sleep tight.", "named"), ("Yeah", "named"), ("Please don't", ""), ("And then she said", ""), ("The captain told you to", "")])
def test_what_was_said_before_a_pause_may_make_it_something_else(before, how):
    assert to_bed("go to bed, Loopy", before) == how


def test_a_good_night_is_known_in_the_ways_people_say_it():
    assert all(map(says_good_night, ("Good night!", "The geese wish you a goodnight", "Night night, Loopy", "Sleep well.", "Sweet dreams.")))
    assert not any(map(says_good_night, ("The foghorn went all night.", "Did the geese sleep?")))


async def sent(*lines, alone=True, ours=True, seconds=1.1, patient=True, reply=None):
    """What the app was asked to do after these lines, each (words, begin, end) on the clock of the connection, and what the voice was told."""
    calls, mind = [], Mind(ours=ours)
    mind.newest, mind.alone = (0., "loopy", 1., ("looks",), 0.), lambda begin, end: alone

    def dispatch(name, args, ident):
        calls.append((name, args))
        return dict(accepted=True, reason="sleep_requested") | (reply or {})

    async with patient_rig(judging=lambda: mind, extra_tools=runtime_tools(False), on_tool=dispatch) as (provider, peer, _):
        provider.functions.patient = patient
        for words, begin, end in lines:
            peer.user(words, begin, end)
            await asyncio.sleep(.02)
        await until(lambda: provider.functions.turn is not None)
        await asyncio.sleep(seconds)
        return calls, [e["content"] for e in peer.sent if e["type"] == "session.instructions.append" and "camera" not in e["content"]]


SLEEPS = [("runtime_sleep", {})]


async def test_with_her_name_she_goes_at_once():
    calls, told = await sent(("Hey robot, go", 200, 700), (" to bed now, Loopy", 700, 1300))  # the first piece alone is the order to go on
    assert calls == SLEEPS and not told


async def test_not_before_they_have_finished():
    assert (await sent(("Well then, go to bed, Loopy", 100, 900), seconds=.3))[0] == []
    assert (await sent(("Well then, go to bed, Loopy", 100, 900), (" when the tide turns", 900, 1400)))[0] == []


async def test_without_her_name_it_takes_a_good_night_and_nobody_else_there():
    """One may send the other to bed, and that one then says good night to her. She isn't meant by it."""
    assert (await sent(("Right, get to bed.", 100, 900)))[0] == []
    assert (await sent(("Nighty night. Sleep tight.", 200, 1400), (" Now then, off to sleep with you.", 3900, 5100)))[0] == SLEEPS
    assert (await sent(("Nighty night. Go to bed.", 100, 900), alone=False))[0] == []  # to somebody else, although her judgment took the newest line for hers
    assert (await sent(("Nighty night. Go to bed.", 100, 900), alone=False, ours=False))[0] == []
    assert (await sent(("Go to bed, Loopy.", 100, 900), ours=False))[0] == []  # "and then I say: go to bed, Loopy", to somebody else


async def test_the_fixed_plans_still_leave_it_to_the_helper():
    assert (await sent(("Go to bed, Loopy.", 100, 900), patient=False))[0] == []


async def test_it_happens_once_and_her_hat_comes_off_first():
    calls, told = await sent(("Go to bed, Loopy.", 100, 900), seconds=1.6, reply=dict(reason="waits_for_her_hat", result="Not yet: your hat is still on."))
    assert calls == SLEEPS and told == ["Not yet: your hat is still on."]


async def test_what_the_helper_calls_afterwards_is_not_done_again():
    calls = []

    def dispatch(name, args, ident):
        calls.append(name)
        return dict(accepted=True, reason="sleep_requested")

    async with patient_rig(judging=lambda: Mind(), extra_tools=runtime_tools(False), on_tool=dispatch) as (_, peer, _):
        peer.user("Go to bed, Loopy.", 100, 900)
        await until(lambda: calls, timeout=3)
        peer.function("runtime_sleep", 900)
        await until(lambda: peer.results)
        assert calls == ["runtime_sleep"] and peer.results[0]["status"] == "already_handled"


async def test_a_no_in_the_caption_before_it_still_counts():
    assert (await sent(("Please don't", 100, 900), (" go to bed, Loopy.", 2600, 3400)))[0] == []


async def test_what_two_people_say_in_one_caption_is_no_order():
    """Ada calls her, and Bruno sends somebody else to bed."""
    two = SimpleNamespace(spans=[SimpleNamespace(speaker=who, text="", start=0., end=1.) for who in ("one", "two")])
    calls = []
    async with patient_rig(judging=lambda: Mind(), extra_tools=runtime_tools(False), on_tool=lambda name, *_: calls.append(name) or dict(accepted=True, reason="sleep_requested")) as (provider, peer, _):
        provider._speakers = lambda *_: two
        peer.user("Loopy, go to bed.", 100, 900)
        await asyncio.sleep(1.1)
        assert calls == []


NIGHT, TO_BED, BOTH = "Night night, Loopy.", "Well then, go to bed, Loopy.", "Sleep tight, robot. Go to bed now."


@pytest.mark.parametrize("lines, says, hers, still", [  # (words, when the last of them was written down), what she said and when, when her voice last came, on a clock that says 100
    ([(BOTH, 99.4)], None, None, True),  # nothing of it yet
    ([(BOTH, 97.)], None, None, False),  # nor will there be
    ([(BOTH, 98.)], None, 99.9, True),  # she has just begun
    ([(BOTH, 98.)], None, 99.5, False),
    ([(NIGHT, 90.), (TO_BED, 99.4)], ("Night, Ada. I'll mind the lighthouse.", 92.), 94., False),  # she had said it before they sent her
    ([(NIGHT, 90.), (TO_BED, 99.4)], ("Still a robot.", 92.), 94., True),  # that was no good night
    ([(BOTH, 99.4)], ("Goodnight, Ada", 99.), 85., True)])  # it waits until they have finished, and nobody has heard it yet
async def test_her_own_good_night_is_waited_for_unless_she_has_said_it(lines, says, hers, still):
    """The helper calls some 1.4 s after the last word, and by the words it's .6. Her voice comes after some 2.7, so without this nobody gets a good night back."""
    now = [100.]
    async with patient_rig(clock=lambda: now[0]) as (provider, _, outputs):
        if says:
            now[0] = says[1]
            provider._note_question(dict(delta=says[0], start_ms=0, end_ms=900))
            now[0] = 100.
        for words, at in lines:
            provider.functions.user(SimpleNamespace(text=words, at=at))
        provider._last_remote_voice = -float("inf") if hers is None else hers
        assert bool(provider.good_night()) is still
        provider.functions.patient = False
        assert not provider.good_night()


@pytest.mark.parametrize("words, up", [("No, wait, don't budge.", True), ("Stop!", True), ("Don't go yet, the geese are back.", True), ("Not yet, Loopy.", True), ("Sweet dreams.", False), ("That was a damp regatta.", False), ("Go to sleep now, Loopy.", False)])
@pytest.mark.parametrize("settled", [True, False])
async def test_whoever_changes_their_mind_while_she_says_it_has_her_stay_up(words, up, settled):
    async with patient_rig(judging=lambda: Mind(), extra_tools=runtime_tools(False), on_tool=lambda *_: dict(accepted=True, reason="sleep_requested")) as (provider, peer, _):
        peer.user("No more dancing, geese. Go to bed, Loopy.", 100, 900)
        await until(lambda: provider.functions.turn is not None and "Loopy" in provider.functions.turn.text, timeout=3)
        if settled:  # or it becomes one line with the order
            await until(lambda: not provider.captions, timeout=3)
        provider._bed, provider._bed_said = provider.functions.turn, len(provider.functions.turn.text)  # the helper has understood it
        assert not provider.wanted_up()  # by no word of the order itself
        peer.user(" " + words, 5000, 5900)
        await until(lambda: provider.functions.turn.text.endswith(words), timeout=3)
        assert (provider.functions.turn is provider._bed) is not settled
        assert provider.wanted_up() is up
