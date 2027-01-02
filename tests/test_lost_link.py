"""The link to the robot is lost in the middle of Play, on virtual time: the production host, writer, recovery, policy and stream."""

import asyncio
import math
import time
import urllib.error
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.contracts.performance import Seen
from loopy.judgment.mind import LiveMind
from loopy.motion.body import SLEEP, BodyState
from loopy.motion.body_policy import SPOKEN_HOLD_S
from loopy.motion.motion_stream import ACCEL, DT
from loopy.motion.stream_body import SHOWN_S
from loopy.runtime.app import motor_writer
from loopy.runtime.link import MotionRecovery
from tests.test_live_mind import Reader
from tests.test_live_play import Ears
from tests.test_live_visits import Crowd
from tests.test_look_around import Room, room_play
from tests.test_stops import Song, microphone, set_off, tell
from tests.test_stream_body import (  # noqa: F401
    BODY,
    PITCH,
    YAW,
    Play,
    Robot,
    bank,
    command,
    play,
    virtual,
)

HEAD, EARS, DANCES = slice(0, BODY + 1), slice(4, 6), ("groove", "headbang")
SEES_S = .43  # a picture is so old when it arrives


class Link:
    """The way between Play and a robot. While it is ``down`` nothing gets through, and the SDK notices after a second. Once it is back all
    that was held up arrives in one go: what was sent, and the last hundred states, which are old by then."""

    def __init__(self):
        self.down, self.control, self.ident = False, "enabled", None
        self.sent = self.body = self.known = None  # what the robot was sent last, where it is, and where the SDK has it
        self.wire, self.states, self.messages, self.heard_at, self.answers_in = None, deque(maxlen=100), 0, time.monotonic(), .05
        self.held = self.at_rest = None  # where somebody holds it, and where it was when Play last asked the daemon

    # What Play is given.

    def robot(self, motion):
        link = self

        class Linked(Robot):
            def set_target(self, **target):
                if time.monotonic() - link.heard_at > 1.:
                    raise ConnectionError("lost heartbeat")
                super().set_target(**target)
                link.wire = np.array(self.rows[-1])

        return Linked(motion)

    async def write(self, host, robot):
        await motor_writer(host, robot, recovery=host.motion_recovery)

    def jobs(self, host):
        self.recovery = host.motion_recovery = MotionRecovery(host, self, self.read, clock=time.monotonic)
        return dict(link=self.run(), recovery=self.recovery.run())

    async def run(self):
        while True:
            if not self.down and self.wire is not None:
                self.sent = self.wire
            if self.sent is not None:
                self.body = self.sent.copy() if self.body is None else self.body + .3 * (self.sent - self.body)
                if self.held is not None:
                    self.body = self.held.copy()
                self.states.append(self.body.copy())
            if not self.down:
                for _ in range(min(20, len(self.states))):
                    self.known = self.states.popleft()
                    self.messages, self.heard_at = self.messages + 1, time.monotonic()
                    await asyncio.sleep(0)
            await asyncio.sleep(.02)

    # What the recovery asks.

    def transport(self):
        return dict(sdk_alive=time.monotonic() - self.heard_at < 1., socket_state="OPEN", close_code=None, receiver_alive=True)

    def dead(self):
        return False

    async def stream_fresh(self, window_s, max_gap_s, *, still=lambda: True):
        end = None
        while True:
            known, waits = self.messages, time.monotonic() + max_gap_s
            while self.messages == known:
                if time.monotonic() > waits:
                    return False
                await asyncio.sleep(.001)
            if not still():
                return False
            end = time.monotonic() + window_s if end is None else end
            if time.monotonic() >= end:
                return True

    def head_matrix(self):
        from reachy_mini.utils import create_head_pose

        roll, pitch, yaw, _, _, _, x, y, z = self.known
        return create_head_pose(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw, degrees=True)

    def antennas(self):
        return list(np.radians(self.known[EARS]))

    async def read(self):
        """The daemon says where it is when it answers, and not when it was asked."""
        await asyncio.sleep(self.answers_in)
        if self.down:
            raise urllib.error.URLError("unreachable")
        if self.ident is not None:
            raise RuntimeError("Robot hardware identity mismatch")
        self.at_rest = self.body.copy()
        roll, pitch, yaw, body, right, left, x, y, z = map(float, self.body)
        return dict(control_mode=self.control, body_yaw=math.radians(body), antennas_position=[math.radians(right), math.radians(left)],
                    head_pose=dict(roll=math.radians(roll), pitch=math.radians(pitch), yaw=math.radians(yaw), x=x, y=y, z=z))


async def film(p, eyes):
    """Pictures are of no use while nobody knows where the head was as they were taken."""
    ready_at = math.inf
    while True:
        ready_at = min(ready_at, time.monotonic()) if p.policy.ready() else math.inf
        if time.monotonic() - ready_at >= SEES_S:
            eyes.look()
        await asyncio.sleep(1 / 15)


def lost(bank, story, **options):  # noqa: F811
    """A session with the link, somebody opposite and, unless ``song`` is off, a song that she dances to."""
    song = options.pop("song", True)

    async def session():
        link, eyes = Link(), Crowd(p1=12.)
        async with play(bank, eyes=eyes, mind=LiveMind(Reader(), seed=1), ears=Song() if song else Ears(), link=link, **options) as p:
            p.link, p.eyes = link, eyes
            jobs = [asyncio.create_task(microphone(p)), asyncio.create_task(film(p, eyes))]
            try:
                if song:
                    await p.until(lambda: dances(p), 30)
                await asyncio.sleep(3.)
                await story(p)
                assert len(p.robot.writers) == 1 and p.body.total_failures == 0
            finally:
                for job in jobs:
                    job.cancel()

    return session()


def dances(p):
    return p.motion.body.state == BodyState.AWAKE and p.doing in DANCES and p.body.stream.status(p.host.clock())["stage"] == "play"


async def lose(p, seconds):
    """The link is gone for so long, and the writer has noticed. Returns when it was back."""
    p.link.down = True
    await asyncio.sleep(seconds)
    assert not p.motion.enabled and p.host.motion_fault == "sdk_connection_lost"
    p.link.down = False
    return p.host.clock()


async def recovered(p, limit=6.):
    """Until motion is on again. Returns when that was and how she took it up."""
    await p.until(lambda: p.motion.enabled, limit)
    return p.host.clock(), p.host.motion_diagnostics["resume"]


def gently(p, since):
    """The first pose sent is where she was measured, and from there she sets off without a jolt."""
    rows = p.robot.since(since)
    assert abs(rows[0] - p.link.at_rest)[:6].max() < 1. and abs(np.diff(rows[:100, HEAD], n=2, axis=0) / (ACCEL[HEAD] * DT**2)).max() < 1.1


@pytest.mark.parametrize("gone_s", [1.3, 3., 7.])
def test_lost_in_a_dance_she_dances_again_four_seconds_after_the_link_is_back(bank, virtual, gone_s):  # noqa: F811
    async def story(p):
        back = await lose(p, gone_s)
        on, how = await recovered(p)
        assert how == "go_on" and 3. < on - back < 3.5 and p.motion.body.state == BodyState.AWAKE
        await p.until(lambda: dances(p), 2.)
        assert p.host.clock() - back < 4.2
        await asyncio.sleep(3.)
        gently(p, on)
        assert dances(p) and np.ptp(p.robot.since(p.host.clock() - 2.)[:, PITCH]) > 8

    virtual(lost(bank, story))


def test_a_song_that_ended_during_the_loss_is_not_danced_to(bank, virtual):  # noqa: F811
    async def story(p):
        p.link.down = True
        await asyncio.sleep(1.5)
        p.body.ears.beat, p.body.ears.heard = lambda now: None, lambda now: [Seen("music_stop", now)]
        await lose(p, 1.)
        await recovered(p)
        await asyncio.sleep(4.)
        assert not dances(p)

    virtual(lost(bank, story))


def test_she_looks_at_whoever_is_there_where_they_are_now(bank, virtual):  # noqa: F811
    async def story(p):
        assert abs(p.motion.pose.yaw - 12.) < 5
        p.link.down = True
        await asyncio.sleep(1.5)
        p.eyes.people["p1"] = -25.
        await lose(p, 1.5)
        _, how = await recovered(p)
        assert how == "go_on" and abs(p.motion.pose.yaw - 12.) < 6
        await asyncio.sleep(2.)
        assert abs(p.motion.pose.yaw + 25.) < 6

    virtual(lost(bank, story, song=False))


APART = dict(as_it_was=[0, 0, 0, 0, 0, 0, 0, 0, 0], sunk=[0, 14., 0, 0, 0, 0, -.01, 0, -.03], head=[0, 0, 7., 0, 0, 0, 0, 0, 0],
             torso=[0, 0, 0, -7., 0, 0, 0, 0, 0], moved=[0, 0, 0, 0, 0, 0, 0, 0, .011], ear=[0, 0, 0, 0, -130., 0, 0, 0, 0])


@pytest.mark.parametrize("what", APART)
def test_a_body_that_is_not_where_it_was_sent_is_lifted_as_ever(bank, virtual, what):  # noqa: F811
    async def story(p):
        p.link.down = True
        await asyncio.sleep(1.5)
        p.link.held = p.link.wire + APART[what]
        if what == "ear":  # farther round than she puts it herself, wherever the dance had it
            p.link.held[4] = -130.
        back = await lose(p, 1.)
        on, how = await recovered(p)
        assert on - back > 3. and how == ("go_on" if what == "as_it_was" else "wake_lift")
        if how == "wake_lift":
            p.link.held = None
            await p.until(lambda: p.motion.body.state == BodyState.AWAKE, 6.)
            assert p.host.clock() - on > 1.9

    virtual(lost(bank, story))


def test_nothing_happens_while_somebody_moves_her(bank, virtual):  # noqa: F811
    async def story(p):
        back = await lose(p, 3.)
        for i in range(100):  # five seconds, two degrees a second
            p.link.held = p.link.sent + [0, 0, .1 * i, 0, 0, 0, 0, 0, 0]
            await asyncio.sleep(.05)
            assert not p.motion.enabled and (i < 10 or p.link.recovery.reason == "pose_moving")
        on, how = await recovered(p)
        assert on - back > 7. and how == "wake_lift"

    virtual(lost(bank, story))


def test_motors_that_were_switched_off_during_it_stay_off(bank, virtual):  # noqa: F811
    async def story(p):
        p.link.down, p.link.control = True, "disabled"
        await lose(p, 3.)
        await asyncio.sleep(8.)
        assert not p.motion.enabled and (p.link.recovery.state, p.link.recovery.reason) == ("blocked", "motor_control_not_enabled")

    virtual(lost(bank, story))


def test_asleep_she_stays_as_she_is(bank, virtual):  # noqa: F811
    async def story(p):
        assert command(p.host, "sleep", "night")["accepted"]
        await p.until(lambda: p.motion.body.state == BodyState.ASLEEP)
        await asyncio.sleep(1.)
        await lose(p, 3.)
        on, how = await recovered(p)
        await asyncio.sleep(3.)
        assert how == "hold" and p.motion.body.state == BodyState.HELD and np.ptp(p.robot.since(on), axis=0).max() < 1e-6

    virtual(lost(bank, story, song=False))


def test_lost_while_waking_she_is_lifted(bank, virtual):  # noqa: F811
    async def story(p):
        assert command(p.host, "sleep", "night")["accepted"]
        await p.until(lambda: p.motion.body.state == BodyState.ASLEEP and p.host.runtime.snapshot.resources_closed)
        assert command(p.host, "wake", "morning")["accepted"]
        await asyncio.sleep(.8)
        assert p.motion.body.state == BodyState.WAKING
        await lose(p, 3.)
        assert (await recovered(p))[1] == "wake_lift"

    virtual(lost(bank, story, song=False))


def test_a_new_day_that_began_during_it_begins_with_the_lift(bank, virtual):  # noqa: F811
    async def story(p):
        p.stop()
        p.link.down = True
        await asyncio.sleep(1.5)
        assert command(p.host, "sleep", "night")["accepted"]
        await p.until(lambda: p.host.runtime.snapshot.resources_closed)
        assert command(p.host, "wake", "morning")["accepted"]
        await lose(p, 1.)
        assert (await recovered(p))[1] == "wake_lift" and not p.policy.hold_until

    virtual(lost(bank, story, song=False))


def test_twice_in_a_minute_is_borne_and_two_that_do_not_hold_are_the_end_of_it(bank, virtual):  # noqa: F811
    async def story(p):
        for _ in range(2):
            await lose(p, 2.)
            assert (await recovered(p))[1] == "go_on"
            await asyncio.sleep(12.)
            assert dances(p)
        await lose(p, 2.)
        await recovered(p)
        await lose(p, 2.)  # the fourth
        await asyncio.sleep(10.)
        assert not p.motion.enabled and (p.link.recovery.state, p.link.recovery.reason) == ("exhausted", "recovery_budget_exhausted")

    virtual(lost(bank, story))


def test_three_in_a_row_are_the_end_of_it(bank, virtual):  # noqa: F811
    async def story(p):
        for _ in range(2):
            await lose(p, 2.)
            await recovered(p)
        await lose(p, 2.)
        await asyncio.sleep(10.)
        assert not p.motion.enabled and (p.link.recovery.state, p.link.recovery.reason) == ("exhausted", "recovery_did_not_hold")

    virtual(lost(bank, story))


def test_nobody_notices_less_than_a_second(bank, virtual):  # noqa: F811
    async def story(p):
        p.link.down = True
        await asyncio.sleep(.8)
        p.link.down = False
        await asyncio.sleep(1.)
        assert p.motion.enabled and dances(p) and not p.link.recovery.faults and np.diff(p.robot.times).max() < .05

    virtual(lost(bank, story))


@pytest.mark.parametrize("ident,answers_in", [(None, 1.5), ("another", .05)])
def test_a_daemon_that_answers_late_or_is_another_one(bank, virtual, ident, answers_in):  # noqa: F811
    async def story(p):
        back = await lose(p, 2.)
        p.link.ident, p.link.answers_in = ident, answers_in
        if ident:
            await asyncio.sleep(12.)
            assert not p.motion.enabled and p.link.recovery.reason == "health_unverified"
        else:
            on, how = await recovered(p, 8.)
            assert on - back > 4.5 and how == "go_on"

    virtual(lost(bank, story))


@pytest.mark.parametrize("why", ["shell", "plans"])
def test_too_close_to_the_shell_or_with_the_fixed_plans_she_is_lifted_as_ever(bank, virtual, why):  # noqa: F811
    async def story(p):
        await lose(p, 2.)
        if why == "shell":
            p.motion.reach.clear = lambda *_: False
        else:
            p.body.fault = "the stream is off"
        assert (await recovered(p))[1] == "wake_lift"

    virtual(lost(bank, story))


def test_she_hears_on_while_it_is_gone_but_not_asleep(bank, virtual):  # noqa: F811
    async def story(p):
        p.body.ears.hear = lambda pcm, at: heard.append(at)
        for asleep in (False, True):
            await lose(p, 2.)
            heard = []
            p.policy.offer_audio(SimpleNamespace(pcm=bytes(640), sequence=1, captured_at=p.host.clock()))
            assert bool(heard) != asleep and not p.policy.ready()
            await recovered(p)
            if not asleep:
                assert command(p.host, "sleep", "night")["accepted"]
                await p.until(lambda: p.motion.body.state == BodyState.ASLEEP)

    virtual(lost(bank, story, song=False))


def still_since(p, at):
    return np.ptp(p.robot.since(at)[:, HEAD], axis=0).max() < .5


@pytest.mark.parametrize("sunk", [False, True])
@pytest.mark.parametrize("who", ["somebody", "the voice"])
def test_lost_in_a_hold_she_holds_on(bank, virtual, who, sunk):  # noqa: F811
    async def story(p):
        if who == "somebody":
            tell(p, "Hold still!")
        else:
            p.stop()
        await asyncio.sleep(1.)
        until = p.policy.hold_until
        await lose_sunk(p) if sunk else await lose(p, 3.)
        _, how = await recovered(p)
        assert how == ("wake_lift" if sunk else "go_on")
        p.link.held = None
        await p.until(lambda: p.motion.body.state == BodyState.AWAKE)
        at = p.host.clock()
        await asyncio.sleep(until - at - .5)
        assert at < until - 5 and p.policy.hold_until == until and still_since(p, at)

    virtual(lost(bank, story))


async def lose_sunk(p):
    p.link.down = True
    await asyncio.sleep(.5)
    p.link.held = p.link.body + [0, 14., 0, 0, 0, 0, -.01, 0, -.03]
    return await lose(p, 2.)


@pytest.mark.parametrize("way", ["quick", "told", "ear"])
@pytest.mark.parametrize("words,after_s,holds", [("Stop!", 1.5, True), ("Stop!", 7., True), ("Hold still.", 7., True), ("What a day.", 1.5, False)])
def test_a_stop_said_while_it_was_gone_counts_when_she_can_move(bank, virtual, words, after_s, holds, way):  # noqa: F811
    async def story(p):
        p.link.down = True
        await asyncio.sleep(after_s)
        if way != "ear":
            tell(p, words, quick=way == "quick")
        elif holds:
            p.body.ears.say(p.host.clock())
        await lose(p, 2.)
        on, how = await recovered(p)
        assert how == "go_on" and p.policy.spoken_hold == holds
        await asyncio.sleep(8.)
        assert still_since(p, on) == holds and dances(p) != holds

    virtual(lost(bank, story))


@pytest.mark.parametrize("way,when,holds", [("quick", "lifted", True), ("told", "lifted", True), ("ear", "lifted", True), ("ear", "just before", True), ("told", "gone", True), ("quick", "never", False)])
def test_a_stop_said_while_she_is_lifted_counts_once_she_stands(bank, virtual, way, when, holds):  # noqa: F811
    async def story(p):
        def stop():
            p.body.ears.say(p.host.clock()) if way == "ear" else tell(p, "Stop!" if holds else "What a day.", quick=way == "quick")
        back = await lose_sunk(p)
        if when != "lifted":
            await asyncio.sleep(2.6 if when == "just before" else 0.)
            stop()
        on, how = await recovered(p)
        assert how == "wake_lift" and on > back
        p.link.held = None
        if when == "lifted":
            await asyncio.sleep(1.)
            assert p.motion.body.state == BodyState.WAKING
            stop()
        await p.until(lambda: p.motion.body.state == BodyState.AWAKE, 6.)
        assert p.host.clock() - on > 1.9  # the lift itself goes on, because only up there is nothing in the way
        up = p.host.clock()
        await asyncio.sleep(8.)
        assert p.policy.spoken_hold == holds == still_since(p, up + .3) and dances(p) != holds
        if holds:
            await asyncio.sleep(SPOKEN_HOLD_S)
            assert not p.policy.spoken_hold and not dances(p)  # nor to the same song later

    virtual(lost(bank, story))


@pytest.mark.parametrize("words", ["Dance again!", "You can move again."])
def test_a_stop_that_is_taken_back_in_the_lift_is_none(bank, virtual, words):  # noqa: F811
    async def story(p):
        await lose_sunk(p)
        await recovered(p)
        p.link.held = None
        await asyncio.sleep(.4)
        tell(p, "Stop!")
        await asyncio.sleep(1.2)
        tell(p, words)
        assert p.motion.body.state == BodyState.WAKING
        await p.until(lambda: p.motion.body.state == BodyState.AWAKE and dances(p), 9.)
        assert not p.policy.spoken_hold

    virtual(lost(bank, story))


def test_the_lift_of_a_new_day_hears_no_stop(bank, virtual):  # noqa: F811
    """Her own motors are loud then, and there is nothing to stop yet."""
    async def story(p):
        assert command(p.host, "sleep", "night")["accepted"]
        await p.until(lambda: p.motion.body.state == BodyState.ASLEEP, 15.)
        assert command(p.host, "wake", "morning")["accepted"]
        await p.until(lambda: p.motion.body.state == BodyState.WAKING, 10.)
        assert not p.policy.hears

    virtual(lost(bank, story, song=False))


def test_after_a_stop_said_while_it_was_gone_the_same_song_is_not_danced_to_again(bank, virtual):  # noqa: F811
    async def story(p):
        p.link.down = True
        await asyncio.sleep(6.)
        tell(p, "Stop dancing!")
        await lose(p, 1.)
        await recovered(p)
        await asyncio.sleep(SPOKEN_HOLD_S + 3.)
        assert not p.policy.spoken_hold and not dances(p)

    virtual(lost(bank, story))


@pytest.mark.parametrize("words,holds", [("That's enough!", False), ("Stop!", True)])
def test_a_stop_that_was_for_nobody_is_not_for_her_and_a_plain_one_is(bank, virtual, words, holds):  # noqa: F811
    """She only sat there when the link went."""
    async def story(p):
        await asyncio.sleep(SHOWN_S)
        p.link.down = True
        await asyncio.sleep(2.)
        tell(p, words)
        await lose(p, 1.)
        await recovered(p)
        assert p.policy.spoken_hold == holds

    virtual(lost(bank, story, song=False))


@pytest.mark.parametrize("when", ["before", "during"])
def test_told_to_sleep_she_lies_down_once_she_can(bank, virtual, when):  # noqa: F811
    async def story(p):
        if when == "during":
            p.link.down = True
            await asyncio.sleep(1.5)
        assert command(p.host, "sleep", "night")["accepted"]
        await asyncio.sleep(1.)
        assert when == "during" or p.motion.body.state == BodyState.WINDING_DOWN
        await lose(p, 2.)
        on, how = await recovered(p)
        assert how == "lie_down" and p.motion.body.state == BodyState.WINDING_DOWN
        await p.until(lambda: p.motion.body.state == BodyState.ASLEEP, 15.)
        gently(p, on)
        assert p.motion.pose == SLEEP

    virtual(lost(bank, story))


@pytest.mark.parametrize("heard", ["as it went", "as it came back"])
def test_half_a_stop_holds_her_where_she_is_and_not_where_she_was_sent(bank, virtual, heard):  # noqa: F811
    """Only the ear for stops has heard something, and nobody knows yet whether it was one. Meanwhile she has given way a little."""
    async def story(p):
        if heard == "as it went":
            p.body.ears.say(p.host.clock())
            await asyncio.sleep(.1)
            p.policy.offer_audio = lambda obs: None  # and the microphone goes with the body
        p.link.down = True
        await asyncio.sleep(1.5)
        p.link.held = p.link.wire + [2., -2.5, 3., 2., 40., -40., 0., .004, .004]
        await lose(p, 1.)
        await asyncio.sleep(2.8)
        if heard == "as it came back":
            p.body.ears.say(p.host.clock())
        await asyncio.sleep(.1)
        assert p.body.doubt and not p.motion.enabled
        on, how = await recovered(p)
        await asyncio.sleep(1.)
        assert how == "go_on" and abs(p.robot.since(on)[:40] - p.link.at_rest)[:, :6].max() < .1

    virtual(lost(bank, story))


@pytest.mark.parametrize("since", ["the start", "the night"])
def test_whoever_was_lying_or_was_never_woken_is_not_laid_down(bank, virtual, monkeypatch, since):  # noqa: F811
    """To lie down she would first rise. With the night it was "hey" and then "no, sleep" while the link was gone."""
    async def session():
        async with play(bank, link=(link := Link())) as p:
            p.link = link
            if since == "the night":
                await woken(p)
                assert command(p.host, "sleep", "night")["accepted"]
                await p.until(lambda: p.motion.body.state == BodyState.ASLEEP and p.host.runtime.snapshot.resources_closed)
            await asyncio.sleep(1.)
            link.down = True
            await asyncio.sleep(1.5)
            if since == "the night":
                assert command(p.host, "wake", "morning")["accepted"]
                await asyncio.sleep(.5)
                assert command(p.host, "sleep", "again")["accepted"]
            await lose(p, 1.)
            on, how = await recovered(p)
            await asyncio.sleep(3.)
            assert how == "hold" and np.ptp(p.robot.since(on), axis=0).max() < 1e-6

    woken = Play.wake
    monkeypatch.setattr(Play, "wake", lambda p: asyncio.sleep(0))
    virtual(session())


@pytest.mark.parametrize("told", [False, True])
def test_after_a_long_outage_she_lies_down_only_if_somebody_has_told_her_to(bank, virtual, told):  # noqa: F811
    """With ``--robot-outage wait`` the app goes to sleep by itself, and whoever comes back to the robot does not expect it to move."""
    async def story(p):
        p.link.down = True
        await asyncio.sleep(2.)
        if told:
            assert command(p.host, "sleep", "night")["accepted"]
        p.host.enter_robot_unavailable("TimeoutError")
        await asyncio.sleep(20.)
        p.link.down, p.host.audio.last_capture = False, p.host.clock()
        assert p.host.robot_returned() is None
        assert (await recovered(p))[1] == ("lie_down" if told else "hold")

    virtual(lost(bank, story, song=False))


@pytest.mark.parametrize("busy", ["groove", "copy", "named", "robotics", "routine"])
def test_nothing_that_was_asked_for_before_goes_on_by_itself(bank, virtual, busy):  # noqa: F811
    async def story(p):
        await set_off(p, busy)
        run, moves = p.body.run, len(p.motion.movements.recent)
        assert p.policy.busy()
        await lose(p, 3.)
        assert (await recovered(p))[1] == "go_on"
        on = p.host.clock()
        assert run is None or run.outcome
        await asyncio.sleep(4.)
        begun = [e for e in [*p.motion.movements.recent][moves:] if e["phase"] == "start" and e["source"] != "autonomous"]
        assert not p.policy.busy() and p.body.run is None and not begun
        off = np.abs(p.robot.since(on)[:, YAW] - 12.)
        assert off.max() < off[0] + 10 and off[100:].max() < 10  # to whoever is there, with a small look of her own at most, and not on to where it was going

    virtual(lost(bank, story, song=False))


def test_a_search_ends_with_the_link(bank, virtual):  # noqa: F811
    """It would have waited for the body for longer than a short loss takes, and then turned her on to the next place."""
    async def session():
        async with room_play(bank, Room(), er=True, awake=12.) as s:
            assert s.find("lamp")["accepted"]
            await asyncio.sleep(5.)
            s.p.host.withdraw_motion(None)
            await asyncio.sleep(3.2)
            assert [e["status"] for e in s.told("find_object")] == ["stopped"]
            looks = len(looked := s.p.host.embodied.trace.events)
            s.p.motion.reseed(s.p.motion.pose)
            s.p.motion.enabled, s.p.host.motion_fault = True, None
            assert s.p.motion.take_up(True, True) == "go_on"
            await asyncio.sleep(5.)
            assert not [e for e in [*looked][looks:] if e["kind"] == "search_look"] and abs(s.facing[0] - 12.) < 6

    virtual(session())


def test_go_to_sleep_with_the_fixed_plans_leaves_her_as_she_is(bank, virtual):  # noqa: F811
    async def story(p):
        p.body.fault = "the stream is off"
        p.link.down = True
        await asyncio.sleep(1.5)
        assert command(p.host, "sleep", "night")["accepted"]
        await lose(p, 1.)
        assert (await recovered(p))[1] == "hold"

    virtual(lost(bank, story, song=False))


def lines(p):
    return [(text, options["response"]) for text, options in p.host.provider.context if options.get("provenance", "").startswith("link:")]


@pytest.mark.parametrize("gone_s,sunk,words", [(3.9, False, "six"), (3.9, True, "six"), (14.7, False, "17")])
def test_the_voice_is_told_once_and_quietly_when_it_is_over(bank, virtual, gone_s, sunk, words):  # noqa: F811
    async def story(p):
        for times in (1, 2):
            p.link.down = True
            await asyncio.sleep(gone_s - 1.)
            if sunk:
                p.link.held = p.link.body + [0, 14., 0, 0, 0, 0, -.01, 0, -.03]
            await lose(p, 1.)
            await asyncio.sleep(2.)
            assert len(lines(p)) == times - 1
            await recovered(p)
            p.link.held = None
            await asyncio.sleep(14.)
            assert lines(p) == [(f"Your body was gone for {words} seconds. The Wi-Fi had dropped.", False)] * times

    virtual(lost(bank, story))


@pytest.mark.parametrize("why", ["asleep", "plans", "nothing lost"])
def test_nobody_is_told_of_what_nobody_missed(bank, virtual, why):  # noqa: F811
    async def story(p):
        if why == "asleep":
            assert command(p.host, "sleep", "night")["accepted"]
            await p.until(lambda: p.motion.body.state == BodyState.ASLEEP)
        elif why == "plans":
            p.body.fault = "the stream is off"
        provider = p.host.provider
        p.link.down = True
        await asyncio.sleep(.8)
        if why != "nothing lost":
            await lose(p, 2.)
            await recovered(p)
        p.link.down = False
        await asyncio.sleep(3.)
        assert not [1 for provider in (provider, p.host.provider) if provider for _, options in provider.context if options.get("provenance", "").startswith("link:")]

    virtual(lost(bank, story, song=False))
