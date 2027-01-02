"""A plain wish for stillness while somebody has her in their hands. Two things that were built apart and meet there. On the pretended robot, with virtual time."""

import asyncio

import numpy as np
import pytest

from loopy.motion.stream_body import BY_HERSELF
from tests.test_held import carried, notes, rates
from tests.test_stops import rests, tell
from tests.test_stream_body import (  # noqa: F401
    BODY,
    YAW,
    bank,
    virtual,
)

GLUED = "I am setting you on the ledgeWould you not budge an inchPlease halt for a while"


@pytest.mark.parametrize("quick", [True, False])
@pytest.mark.parametrize("words", ["Would you not budge an inch?", "Please halt for a while", "Loopy, stop!"])
def test_she_keeps_still_in_somebodys_hands_when_they_ask(bank, virtual, words, quick):  # noqa: F811
    async def session():
        async with carried(bank) as s:
            p = s.p
            await s.lift()
            await asyncio.sleep(9.)
            at = p.host.clock()
            tell(p, words, quick)
            await asyncio.sleep(1.)
            assert p.policy.spoken_hold and s.hands.on
            await asyncio.sleep(14.)
            assert rests(p, at) <= 12, rests(p, at)
            torso = p.motion.pose.body
            await asyncio.sleep(7.)
            assert not p.policy.spoken_hold and s.hands.on
            since = p.host.clock()
            await asyncio.sleep(20.)
            rows = p.robot.since(since)
            assert np.ptp(rows[:, BODY]) < .01 and abs(rows[-1, BODY] - torso) < .01  # and after that it is as before, in those hands
            assert np.ptp(rows[:, 8]) > .0005 and abs(rows[-200:, YAW] - torso).max() < BY_HERSELF[0] + 8.
    virtual(session())


@pytest.mark.parametrize("words", ["Don't budge, up I carry you", "Would you not budge an inch? up I carry you"])
def test_who_lifts_her_while_she_keeps_still_has_her_in_their_hands(bank, virtual, words):  # noqa: F811
    """She has rested on the desk for seconds by then, and four such seconds from before the alarm must not tell her that she stands there."""
    async def session():
        async with carried(bank) as s:
            p = s.p
            await asyncio.sleep(3.)
            tell(p, words, quick=False)
            await asyncio.sleep(7.)
            assert p.policy.spoken_hold and not s.hands.on
            s.sway = 6.  # up she goes in half a second
            await asyncio.sleep(.5)
            s.alarm, s.sway = True, .6
            await asyncio.sleep(30.)
            assert s.hands.on and len(notes(s, "held")) == 1 and not notes(s, "moved")
            s.sway = 0.
            await p.until(lambda: not s.hands.on, 20.)
    virtual(session())


def test_three_wishes_in_one_breath_while_she_is_set_down(bank, virtual):  # noqa: F811
    async def session():
        async with carried(bank) as s:
            p = s.p
            await s.lift()
            await asyncio.sleep(9.)
            at = p.host.clock()
            for words in ("I am setting you on the ledge", "I am setting you on the ledgeWould you not budge an inch", GLUED):
                p.policy.offer_words("u", words, p.host.clock())
                await asyncio.sleep(2.)
            assert s.body.downs and p.policy.spoken_hold
            assert p.stop()["status"] == "accepted"  # the voice has understood the same
            await asyncio.sleep(9.)
            s.sway = 0.
            await p.until(lambda: not s.hands.on, 8.)
            assert rests(p, at) <= 15
            assert p.policy.hold_until > p.host.clock()
            tell(p, "Alright, carry on", quick=False)
            since = p.host.clock()
            await asyncio.sleep(3.)
            assert np.ptp(p.robot.since(since), axis=0)[:8].max() > .2, "she does not move again at once"
    virtual(session())


def test_a_minute_that_somebody_counts_is_not_cut_short_by_the_voice(bank, virtual):  # noqa: F811
    async def session():
        async with carried(bank) as s:
            p = s.p
            await asyncio.sleep(3.)
            at = p.host.clock()
            tell(p, "Don't twitch for one minute", quick=False)
            await asyncio.sleep(2.)
            p.stop()
            await asyncio.sleep(55.)
            assert rests(p, at) <= 15
            await asyncio.sleep(6.)
            assert not p.policy.hold_until
    virtual(session())


def test_a_stop_in_a_dance_with_alarms_in_it(bank, virtual):  # noqa: F811
    """Words about holding her, and then a song. She dances to it with such swing that the sensor takes it for hands."""
    async def session():
        async with carried(bank) as s:
            p = s.p
            tell(p, "Would you sneeze if I held you", quick=False)
            await asyncio.sleep(5.)
            p.perform(dict(skill="groove", target="speaker", for_s=30.))
            for _ in range(4):
                await asyncio.sleep(2.)
                s.alarm = True
            await asyncio.sleep(.3)
            assert not s.hands.on and p.doing == "groove"
            at = p.host.clock()
            tell(p, "Loopy, stop!")
            await asyncio.sleep(.5)
            s.alarm = True  # her own braking
            await asyncio.sleep(5.)
            assert p.policy.spoken_hold and rests(p, at) <= 15 and not s.hands.on and not notes(s, "held")
    virtual(session())


def test_a_knock_and_a_hand_that_turns_her(bank, virtual):  # noqa: F811
    async def session():
        async with carried(bank) as s:
            p = s.p
            await asyncio.sleep(3.)
            s.alarm = True  # a knock, and nobody has said anything
            await asyncio.sleep(2.)
            assert not s.hands.on and not notes(s, "held")
            tell(p, "Let me turn you towards the geese", quick=False)
            await asyncio.sleep(1.)
            s.alarm = True
            await asyncio.sleep(.3)
            assert s.hands.on
            tell(p, "Stop", quick=False)  # she only feels for hands
            at = p.host.clock()
            await asyncio.sleep(1.)
            assert p.policy.spoken_hold
            await p.until(lambda: not s.hands.on, 12.)  # she stands on the desk all the while
            assert p.policy.spoken_hold and rests(p, at) <= 12
            s.alarm = True  # one more knock, so soon after that
            await asyncio.sleep(.3)
            assert s.hands.on
            await p.until(lambda: not s.hands.on, 12.)
            await asyncio.sleep(16.)
            since = p.host.clock()
            await asyncio.sleep(10.)
            assert np.ptp(p.robot.since(since), axis=0)[:3].max() > .2 and not s.body.taken and not s.body.stream.holding.any()
            assert rates(p.robot.since(since))[BODY] < 16.
    virtual(session())
