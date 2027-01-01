"""Held, watching, with a hat on and told to stop: what was built apart and has to work together. On the pretended robot, with virtual time."""

import asyncio

import numpy as np
import pytest

from loopy.judgment.reaction import Reaction
from loopy.motion import gentle
from loopy.motion.motion_stream import ACCEL
from loopy.perception.held import HAT_S, STANDS_S, Held, carries
from tests.test_hat_guard import rates, wears
from tests.test_held import carried, notes
from tests.test_stops import rests, tell
from tests.test_stream_body import (  # noqa: F401
    BODY,
    ROLL,
    YAW,
    bank,
    play,
    virtual,
)


async def shown_the_view(s):
    """Somebody holds her up to a view and says so."""
    s.body.keeps_looking = True
    await s.lift()
    tell(s.p, "Up we go. What a view", quick=False)
    assert s.p.ask(movement="look_left", degrees=40, endpoint="hold")["status"] == "accepted"
    await s.p.until(lambda: s.body.watch is not None, 10.)
    return s.body.watch


def test_she_watches_from_somebodys_hands_and_feels_all_the_same_that_she_stands(bank, virtual):  # noqa: F811
    """A watch that counted as something to do would keep her from resting, and on the desk she would take herself to be held until it is over: up to two minutes."""
    async def session():
        async with carried(bank) as s:
            watch, p = await shown_the_view(s), s.p
            since, torso = p.host.clock(), p.motion.pose.body
            await asyncio.sleep(30.)
            rows = p.robot.since(since)
            assert s.body.watch is watch and s.hands.on and s.hands.sways > .25  # she has felt the hands
            assert abs(rows[:, YAW] - watch.place[0]).max() < 9. and np.ptp(rows[:, BODY]) < .01 and abs(rows[:, YAW] - torso).max() < 45.
            assert np.ptp(rows[:, 4:6], axis=0).min() > 2.  # and is no statue
            s.sway, at, place = 0., p.host.clock(), watch.place[0]  # she is set down without a word
            await p.until(lambda: not s.hands.on, 20.)
            assert p.host.clock() - at < 18. and s.body.watch is watch
            s.lookout._stands(-20., p.host.clock())  # and the pictures say that she faces another way now
            await asyncio.sleep(6.)
            assert s.body.watch is watch and watch.place[0] == pytest.approx(place + 20.) and abs(p.motion.pose.yaw - watch.place[0]) < 7.
    virtual(session())


def test_a_doze_in_somebodys_hands_does_not_keep_her_from_feeling_that_she_stands(bank, virtual):  # noqa: F811
    async def session():
        async with carried(bank) as s:
            p = s.p
            await s.lift()
            step = s.body.mind.step
            s.body.mind.step = lambda *a, **k: step(*a, **k)._replace(reaction=None, reflex=None)
            assert s.body.react(p.host.clock(), Reaction("start", "doze", "", None, "sleepy", .5, .1, hold_s=20.))
            await p.until(lambda: s.body.stream.status(p.host.clock())["stage"] == "held", 15.)
            s.sway = 0.
            await p.until(lambda: not s.hands.on, 25.)
    virtual(session())


@pytest.mark.parametrize("words, held", [("", False), ("Let me take her crown off", False), ("Now I lift her hat over the gulls", False), ("I'm holding you while I do this", True)])
def test_hands_at_her_hat_are_nobodys_hands_unless_they_say_so(bank, virtual, words, held):  # noqa: F811
    async def session():
        async with carried(bank) as s:
            p, switch = s.p, wears(s.p)
            await s.lift()
            s.sway = 0.
            await p.until(lambda: not s.hands.on, 20.)
            await asyncio.sleep(6.)
            for n in range(1, 1 + len(words.split())):  # she has only just been put down
                p.policy.offer_words("line", " ".join(words.split()[:n]), p.host.clock())
                await asyncio.sleep(.15)
            s.alarm = True  # the hat touches her
            await asyncio.sleep(.8)
            switch(True)  # and a second later its switch says so
            await asyncio.sleep(.3)
            assert s.hands.on == held
            s.alarm = True
            await asyncio.sleep(1.)
            assert s.hands.on == held and s.body.taken == held
            assert held or np.ptp(p.robot.since(p.host.clock() - .5), axis=0).max() < 1e-6  # she keeps still for them
    virtual(session())


@pytest.mark.parametrize("words", ["Let me take her crown off", "Now I lift her hat over the gulls", "Turn her head towards the geese", "I'm holding her golden helmet", "I'll take Loopy's hat", "Turn her gaze a bit", "Turn her volume down"])
def test_words_about_something_of_hers_are_not_about_holding_her(words):
    assert not carries(words)
    knows = Held()
    for n in range(1, 1 + len(words.split())):
        knows.hear(.1 * n, ("told", 1), " ".join(words.split()[:n]))
    knows.alarm(2.)
    assert not knows.on


def test_what_was_said_of_the_last_time_does_not_count_for_hands_at_her_hat():
    knows = Held()
    knows.hear(0., 1, "Up I carry you")
    knows.alarm(1.)
    knows._end(20., "she stands")
    knows.alarm(25., at_hat=True)
    assert not knows.on
    knows.alarm(26.)
    assert knows.on and not knows.said_so
    knows.only_the_hat(26. + HAT_S + 1.)
    assert knows.on  # that was too long ago to have been the hat
    assert STANDS_S < 20.


@pytest.mark.parametrize("wait", [.1, .4, .8])
def test_carry_on_ends_a_stop_that_the_voice_has_asked_for_at_the_same_moment(bank, virtual, wait):  # noqa: F811
    """For half a second after a plain stop she only rests, as more words may follow. A hold of the voice in that time must not take it over, or nobody could end it by a word."""
    async def session():
        async with carried(bank) as s:
            p = s.p
            await s.lift()
            await asyncio.sleep(5.)
            at = p.host.clock()
            tell(p, "Please halt for a while", quick=False)
            await asyncio.sleep(wait)
            assert p.stop()["status"] == "accepted"
            await asyncio.sleep(4.)
            assert p.policy.spoken_hold and rests(p, at) <= 15
            tell(p, "Alright, carry on", quick=False)
            assert not p.policy.hold_until
            since = p.host.clock()
            await asyncio.sleep(4.)
            assert np.ptp(p.robot.since(since), axis=0)[:6].max() > .2
    virtual(session())


@pytest.mark.parametrize("how", [{}, dict(size="maximum"), dict(degrees=25)])
def test_a_tilt_with_a_hat_on_ends_softly(bank, virtual, how):  # noqa: F811
    """An ordinary one would run into the limit at full speed, and the writer would stop it there in one tick."""
    async def session():
        async with play(bank) as p:
            p.face = 14., -9.
            wears(p)(True)
            await asyncio.sleep(6.)
            since = p.host.clock()
            assert p.ask(movement="tilt_left", **how)["status"] == "accepted"
            await asyncio.sleep(4.)
            rows = p.robot.since(since)
            _, push, tilt = rates(rows)
            assert push[ROLL] < .5 * ACCEL[ROLL] and tilt < gentle.TILT - .5 and np.ptp(rows[:, ROLL]) > 4.
    virtual(session())


def test_the_voice_hears_of_the_hands_once(bank, virtual):  # noqa: F811
    async def session():
        async with carried(bank) as s:
            await shown_the_view(s)
            await asyncio.sleep(25.)
            assert len(notes(s, "held")) == 1
    virtual(session())
