"""With her hat on she moves gently, keeps still for the hands at it and does not lie down in it. On the pretended robot, with virtual time."""

import asyncio
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.judgment.mind import LiveMind
from loopy.motion import body_policy, gentle
from loopy.motion.body import BodyState
from loopy.motion.motion_stream import ACCEL, EARS, SHELL
from loopy.motion.reach import CLEARANCE_MM, PITCH_DOWN_MAX, TABLE, use_model
from loopy.operator.cli import hat_on, play_message
from loopy.perception.hat import HANDS_S
from loopy.runtime import hardware
from loopy.runtime.hardware import HardwareController
from loopy.runtime.hats import ASKS_S
from loopy.runtime.hats import wear as give
from loopy.runtime.runtime import Channel, Effect, Source, State
from tests.test_live_mind import Reader
from tests.test_live_play import Ears, Eyes
from tests.test_look_around import Room, around, room_play
from tests.test_lost_link import Link, film
from tests.test_stops import Song, set_off, tell
from tests.test_stream_body import (  # noqa: F401
    PITCH,
    ROLL,
    YAW,
    bank,
    command,
    play,
    virtual,
)

HEAD = [ROLL, PITCH, YAW]


def wears(p, on=False):
    """She has a hat with a sensor, and it was last heard to be off. Returns what a report of its switch does."""
    assert give(p.host, p.motion, p.body) == p.host.hats.run
    p.host.hats.keep = lambda: None
    packets = iter(range(999))

    def switch(on):
        p.host.hats.hat.report(p.host.clock(), on, next(packets), 100)
    switch(on)
    return switch


def rates(rows):
    """(top speed of each axis, top acceleration, top tilt) of what went out."""
    return abs(np.diff(rows, axis=0)).max(0) * 50, abs(np.diff(rows, 2, axis=0)).max(0) * 2500, np.hypot(rows[:, ROLL], rows[:, PITCH]).max()


def told(p):
    return [(text, meta) for text, meta in p.host.provider.context if "your_hat" in text]


@pytest.mark.parametrize("busy", ["groove", "named", "robotics", "routine", "own"])
def test_a_hat_in_the_middle_of_anything_brings_her_to_rest_and_she_stays_so_while_hands_are_at_it(bank, virtual, busy):  # noqa: F811
    async def session():
        async with play(bank, eyes=Eyes(), ears=Song(), mind=LiveMind(Reader())) as p:
            p.face = 14., -9.
            switch = wears(p)
            await set_off(p, busy)
            assert busy == "own" or rates(p.robot.since(p.host.clock() - .5))[0][HEAD].max() > 5
            since = p.host.clock()
            switch(True)
            await asyncio.sleep(HANDS_S - .1)
            assert rates(p.robot.since(since - .1))[1][SHELL].max() <= ACCEL[SHELL].max() * 1.02  # no jolt
            assert np.ptp(p.robot.since(since + .8), axis=0).max() < 1e-6
            assert p.perform(dict(skill="nod"))["status"] == "rejected"
            assert p.ask(movement="nod")["status"] == "rejected"
            look = Effect("er2", p.host.runtime.snapshot.scope, Source.EMBODIED, Channel.MOTION, "look_at", p.host.clock() + 9.)
            assert p.host.outputs.look_at(look, -40., -8., ttl=3.) == "Busy. Nothing queued."
            await asyncio.sleep(1.)
            assert p.perform(dict(skill="nod"))["status"] == "accepted" and p.body.total_failures == 0

    virtual(session())


@pytest.mark.parametrize("skill", ["groove", "headbang", "conducted", "bow", "take_bow", "startle", "laugh", "bounce", "agree_big", "sulk", "droop", "sneeze"])
def test_with_it_on_nothing_is_fast_or_deep_and_a_dance_is_a_sway(bank, virtual, skill):  # noqa: F811
    async def session():
        async with play(bank, ears=Song()) as p:
            p.face = 14., -9.
            switch = wears(p)
            tried = []
            for on in (False, True):
                switch(on)
                await asyncio.sleep(HANDS_S + 1.)
                since, slipped = p.host.clock(), p.body.stream.stats["slipped"]
                assert p.perform(dict(skill=skill, size="maximum", speed="fast", for_s=6.))["status"] == "accepted"
                await asyncio.sleep(1.)
                assert p.doing == skill if not on or skill not in gentle.SWAYS else p.doing == "sway"
                await asyncio.sleep(5.)
                tried.append(rates(p.robot.since(since)))
            (speed, _, tilt), (slow, push, less) = tried
            assert p.body.stream.stats["slipped"] - slipped < 5  # it plans within the limits, and the writer has nothing to hold back
            assert slow[HEAD].max() <= gentle.SPEED + 1e-6 and less <= gentle.TILT + 1e-6 and push[HEAD].max() < .75 * ACCEL[0], (slow, push, less)
            assert slow[HEAD].max() < .8 * speed[HEAD].max() or tilt > less + 2., (speed, tilt)
            assert abs(p.robot.since(since)[:, 6:]).max() <= gentle.SHIFT + 1e-3 and p.body.total_failures == 0
            assert abs(p.robot.since(since + .5)[:, EARS]).max() <= gentle.EARS + 1.  # beside the ears is the band of a cap

    virtual(session())


def test_with_it_on_a_song_is_one_sway(bank, virtual):  # noqa: F811
    """Her judgment wanted a groove, saw a sway and began anew every two and a half seconds, and System 2 heard of each."""
    async def session():
        eyes = Eyes(8.)
        async with play(bank, eyes=eyes, ears=Song(), mind=LiveMind(Reader(), seed=1)) as p:
            filming = asyncio.create_task(film(p, eyes))
            wears(p)(True)
            await p.until(lambda: p.doing == "sway", 30.)
            since = p.host.clock()
            await asyncio.sleep(30.)
            begun = [r for r in p.body.mind.log.issued if r["phase"] == "start" and r["skill"] == "sway" and r["t"] + p.body.mind.began > since]
            assert p.doing == "sway" and len(begun) <= 1 and np.ptp(p.robot.since(since + 20.), axis=0)[ROLL] > 4, begun
            filming.cancel()

    virtual(session())


def test_with_it_on_a_quick_look_ends_without_a_jolt(bank, virtual):  # noqa: F811
    """The writer let her go no faster than 60 degrees a second, the engine did not know that, and the head stopped within a tick once it had caught up."""
    async def session():
        eyes = Eyes(30.)
        async with play(bank, eyes=eyes, ears=Ears(), mind=LiveMind(Reader(), seed=2)) as p:
            filming = asyncio.create_task(film(p, eyes))
            eyes.path = lambda t: dict(roll=14 * math.sin(2.2 * t), pitch=8 * math.sin(3 * t))
            wears(p)(True)
            await asyncio.sleep(HANDS_S + 3.)
            since = p.host.clock()
            for i in range(24):
                eyes.bearing = (-1) ** i * -22.
                p.perform(dict(skill=("tilt", "look", "nod")[i % 3], target="speaker", size="maximum", speed="fast"))
                await asyncio.sleep(1.3 + .1 * (i % 5))
            speed, push, _ = rates(p.robot.since(since))
            filming.cancel()
        assert speed[YAW] > 45 and (push[HEAD] <= ACCEL[HEAD] * 1.05).all(), (speed, push)

    virtual(session())


@pytest.mark.parametrize("way", ["tilt_left", "tilt_right"])
def test_a_hat_put_on_in_the_middle_of_a_tilt_leaves_no_jolt_for_when_the_hands_have_gone(bank, virtual, way):  # noqa: F811
    async def session():
        async with play(bank) as p:
            switch = wears(p)
            await asyncio.sleep(1.)
            since = p.host.clock()
            assert p.ask(movement=way, size="large", speed="fast")["status"] == "accepted"
            while abs(p.motion.pose.roll) < 6.:
                await asyncio.sleep(.02)
            switch(True)
            await asyncio.sleep(1.)
            assert abs(p.motion.pose.roll) > gentle.AXES["roll"] + .3  # the brake has brought her a little beyond what the hat allows
            await asyncio.sleep(HANDS_S + 4.)
            assert (rates(p.robot.since(since))[1][SHELL] <= 1.06 * ACCEL[SHELL]).all() and p.body.total_failures == 0

    virtual(session())


@pytest.mark.parametrize("why", ["asked", "called"])
def test_with_it_on_she_looks_around_as_well(bank, virtual, why):  # noqa: F811
    """A look around has views and no steps to soften. Three calls by somebody whom she does not see must not make her body give up while she has it on."""
    async def session():
        async with room_play(bank, Room(drum=(-60, 8)), awake=5.) as s:
            wears(s.p)(True)
            await asyncio.sleep(HANDS_S + 1.)
            if why == "asked":
                run = around(s)
            else:
                assert s.p.body.seek(s.p.host.clock(), (s.p.host.clock(), -70., ""), asked=True) == "to her right"
                run = s.p.body.run
            await s.p.until(lambda: s.p.body.run is None, 40.)
            assert run.outcome == "finished" and s.p.body.total_failures == 0

    virtual(session())


def test_a_stream_that_has_failed_leaves_her_still_for_the_hands_all_the_same(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank) as p:
            switch = wears(p)
            await asyncio.sleep(2.)
            p.body.fault = "gone"  # then the model's own plans take over again
            p.policy.sample = lambda now, pose: replace(pose, yaw=12 * math.sin(2 * now))
            await asyncio.sleep(2.)
            assert np.ptp(p.robot.since(p.host.clock() - 1.5)[:, YAW]) > 10
            switch(True)
            since = p.host.clock()
            await asyncio.sleep(HANDS_S - .1)
            assert np.ptp(p.robot.since(since + 1.), axis=0).max() < 1e-6

    virtual(session())


def test_a_named_movement_is_planned_gently_and_not_cut_off_at_the_limits(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank) as p:
            p.face = 14., -9.
            wears(p)(True)
            for movement in ("nod", "shake", "tilt_left", "look_right", "look_up"):
                await asyncio.sleep(HANDS_S + 1.)
                since = p.host.clock()
                assert p.ask(movement=movement, size="large", speed="fast")["status"] == "accepted"
                await asyncio.sleep(4.)
                speed, push, tilt = rates(p.robot.since(since))
                assert 5 < speed[HEAD].max() < gentle.SPEED and push[HEAD].max() < 400 and tilt <= gentle.TILT + 1e-6, (movement, speed, push)
                p.ask("Resume.", purpose="release")

    virtual(session())


def test_the_writer_has_the_last_word_on_whatever_else_moves_her(bank, virtual, monkeypatch):  # noqa: F811
    monkeypatch.setattr(body_policy, "unhurried", dict)

    async def session():
        async with play(bank) as p:
            switch = wears(p)
            switch(True)
            await asyncio.sleep(HANDS_S + .5)
            since = p.host.clock()
            for movement in ("nod", "look_down", "look_up", "tilt_left"):
                assert p.ask(movement=movement, size="large", speed="fast", cycles=2)["status"] == "accepted"
                await asyncio.sleep(3.)
            speed, _, tilt = rates(p.robot.since(since))
            assert speed[HEAD].max() <= gentle.SPEED + 1e-6 and 5 < tilt <= gentle.TILT + 1e-6
            assert "hat" in p.ask(performance="dance")["result"]  # a recorded routine

    virtual(session())


def test_a_bang_makes_only_her_ears_jump_and_she_looks_up_no_farther_than_the_hat_allows(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank) as p:
            p.face = 0., -9.
            switch = wears(p)
            switch(True)
            await asyncio.sleep(HANDS_S + 2.)
            since = p.host.clock()
            assert p.body.stream.reflex(since, "start", bearing=20.)
            await asyncio.sleep(1.)
            moved = np.ptp(p.robot.since(since), axis=0)
            assert moved[:4].max() < 1.5 and moved[6:].max() < .001 and moved[4:6].min() > 30
            p.face = 0., -27.  # somebody stands up
            await asyncio.sleep(4.)
            assert -gentle.LOOKS - 1 < p.motion.pose.pitch < -gentle.LOOKS + 3 and p.body.total_failures == 0

    virtual(session())


def test_it_is_far_from_the_shell_wherever_she_may_go_with_it():
    """The box of a hat, 52 by 38 mm and 65 mm above her crown with 2 mm to spare, in the frame of research/measurements/head_reach.py. The rim of
    the shell is at 185 mm. The head may hang six degrees lower than it was told to, or stand fourteen higher, and sink by 12 mm and three more."""
    assert max(PITCH_DOWN_MAX, gentle.TILT) + 14 < 35 and TABLE.lo[3] >= -12 and gentle.SPEED <= 60
    low = 177 - 12 - 3 + 88 * math.cos(math.radians(31)) - math.hypot(37, 28) * math.sin(math.radians(31))
    assert low - 185 > 25
    # And what pulls a hat of 20 g sideways, 23 mm above her crown, at the most that ``rates`` lets pass above
    turn = math.radians(.75 * ACCEL[0])
    pull = .02 * (9.81 * math.sin(math.radians(gentle.TILT)) + .12 * turn)
    assert pull < .1


@pytest.mark.parametrize("model", ["worst", "refined"])
def test_the_limits_and_the_check_of_the_shell_agree(model):
    """``calm`` comes before the writer's own check, which stays as it is. What that makes of a pose is clear of the shell and still no farther out."""
    from loopy.motion import reach
    was = reach.active_model()
    use_model(model)
    try:
        for yaw in range(-50, 51, 10):
            for pitch in range(-24, 25, 4):
                for roll in range(-20, 21, 5):
                    goals = dict(roll=float(roll), pitch=float(pitch), yaw=float(yaw), x=.01, y=0., z=-.012, right=-90., left=20.)
                    gentle.calm(goals, SimpleNamespace(roll=0., pitch=0., x=0., y=0., z=0., right=-10., left=10.))
                    assert goals["right"] == -gentle.EARS and goals["left"] == 20.
                    roll_, pitch_, yaw_, x, y, z = reach.pose_clamp(goals["roll"], goals["pitch"], goals["yaw"], 0., goals["x"], goals["y"], goals["z"])
                    assert reach.head_clearance(roll_, pitch_, yaw_, 0., x, y, z) >= CLEARANCE_MM - 1e-3
                    assert math.hypot(roll_, pitch_) <= gentle.TILT + 1e-6 and max(abs(x), abs(y), abs(z)) <= gentle.SHIFT + 1e-9
    finally:
        use_model(was)


# Sleep and End.


def test_told_to_sleep_with_it_on_she_asks_waits_and_lies_down_once_it_is_off(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank) as p:
            switch = wears(p)
            switch(True)
            await asyncio.sleep(6.)
            reply = p.host.on_tool("runtime_sleep", {}, "c1")
            assert reply["accepted"] and "Ask for it to be taken off" in reply["result"]
            asked = p.host.clock()
            await asyncio.sleep(20.)
            assert p.host.runtime.snapshot.state == State.ENGAGED and p.motion.body.state == BodyState.AWAKE
            assert np.ptp(p.robot.since(asked + 1.), axis=0).max() < 1e-6
            assert "because her hat is on" in p.host.lifecycle_status()["hat"]["stays_up"]
            switch(False)
            off = p.host.clock()
            await asyncio.sleep(HANDS_S - .1)
            assert np.ptp(p.robot.since(asked + 1.), axis=0).max() < 1e-6  # their hands may still be there
            await p.until(lambda: p.motion.body.state == BodyState.ASLEEP)
            assert p.host.runtime.snapshot.state == State.ASLEEP and p.host.clock() - off < 15 and "stays_up" not in p.host.hats.status()

    virtual(session())


def test_when_nobody_takes_it_off_the_talk_ends_and_she_stays_up_with_her_motors_on_until_it_is_off(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank) as p:
            switch = wears(p)
            switch(True)
            await asyncio.sleep(6.)
            assert command(p.host, "sleep")["reason"] == "waits_for_her_hat"
            (text, meta), = told(p)
            assert "Ask for it to be taken off" in text and meta["response"]
            since = p.host.clock()
            await asyncio.sleep(ASKS_S + 60.)
            assert p.host.runtime.snapshot.state == State.ASLEEP and p.motion.body.state == BodyState.HELD and p.motion.enabled
            assert np.ptp(p.robot.since(since + 1.), axis=0).max() < 1e-6 and len(told(p)) == 1
            assert "because her hat is on" in p.host.lifecycle_status()["hat"]["stays_up"]
            p.host.hats.hat.lost()
            await asyncio.sleep(900.)
            assert p.motion.body.state == BodyState.HELD and "when last heard of" in p.host.hats.status()["stays_up"]  # silence is no bare head
            switch(False)
            await p.until(lambda: p.motion.body.state == BodyState.ASLEEP)

    virtual(session())


def test_she_can_be_woken_again_while_she_waits_up_with_it_on(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank) as p:
            wears(p)(True)
            await asyncio.sleep(6.)
            command(p.host, "sleep")
            await asyncio.sleep(ASKS_S + 5.)
            since = p.host.clock()
            await p.host.runtime.wait_for(lambda s: s.resources_closed)
            p.count += 1
            woken = p.host.clock()
            await p.wake()
            assert p.host.clock() - woken < 1.  # she never lay down, so she does not rise
            await asyncio.sleep(3.)
            speed, _, tilt = rates(p.robot.since(since))
            assert speed[HEAD].max() <= gentle.SPEED and tilt <= gentle.TILT and p.host.runtime.snapshot.state == State.ENGAGED
            assert not p.motion.waits_for_hat and p.perform(dict(skill="nod"))["status"] == "accepted"
            assert "stays_up" not in p.host.hats.status()

    virtual(session())


def test_whoever_wants_something_else_meanwhile_does_not_want_her_to_sleep_any_more(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank) as p:
            wears(p)(True)
            await asyncio.sleep(6.)
            p.host.on_tool("runtime_sleep", {}, "c1")
            await asyncio.sleep(5.)
            p.stop()  # "hold still, I'll take it off"
            await asyncio.sleep(1.)
            assert p.host._deferred_sleep
            assert p.perform(dict(skill="nod"))["status"] == "accepted"
            await asyncio.sleep(ASKS_S + 5.)
            assert p.host.runtime.snapshot.state == State.ENGAGED and not p.host._deferred_sleep and not p.host.hats.hat.still(p.host.clock())
            assert p.host._allow_rollover  # the talk goes on, and a voice session that is over gets a new one again

    virtual(session())


def test_a_hold_still_while_the_hat_comes_off_does_not_keep_her_up(bank, virtual):  # noqa: F811
    """Whoever says stop while she says good night wants her up after all. But not with her hat still on."""
    async def session():
        async with play(bank) as p:
            put = wears(p)
            put(True)
            await asyncio.sleep(6.)
            type(p.host.provider).wanted_up, said = lambda self: said, True
            try:
                p.host.on_tool("runtime_sleep", {}, "c1")
                await asyncio.sleep(2.)
                assert p.host._deferred_sleep
                put(False)
                await asyncio.sleep(12.)
                assert p.host.runtime.snapshot.state != State.ENGAGED
            finally:
                del type(p.host.provider).wanted_up

    virtual(session())


def test_hey_loopy_takes_back_a_sleep_that_waited_for_the_hat(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank) as p:
            wears(p)(True)
            await asyncio.sleep(6.)
            command(p.host, "sleep")
            await asyncio.sleep(3.)
            assert p.host.hats.hat.still(p.host.clock())
            p.host._request_wake()
            await asyncio.sleep(1.)
            assert not p.host.hats.hat.still(p.host.clock()) and p.perform(dict(skill="nod"))["status"] == "accepted"

    virtual(session())


def test_a_hat_put_on_as_she_lies_down_stops_her_there(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank) as p:
            switch = wears(p)
            command(p.host, "sleep")
            await p.until(lambda: p.motion.body.phase == "tuck")
            await asyncio.sleep(.8)
            switch(True)
            since = p.host.clock()
            await asyncio.sleep(30.)
            assert p.motion.body.state == BodyState.HELD and np.ptp(p.robot.since(since + .1), axis=0).max() < 1e-6
            switch(False)
            await p.until(lambda: p.motion.body.state == BodyState.ASLEEP)

    virtual(session())


async def end(p, action="release_all"):
    """What ``loopy end`` has the app do, on motors that only pretend. Returns (how it went, why, how long it took)."""
    hard = p.host.hardware
    began = p.host.clock()
    assert hard.submit("end1", action)["accepted"]
    await p.until(lambda: hard.current["status"] in ("completed", "failed"), 90.)
    return hard.current["status"], hard.current["reason"], p.host.clock() - began


def motors(p, monkeypatch):
    hard = p.host.hardware = HardwareController(p.host, p.robot, "127.0.0.2", "nobody")
    power = dict(on=True)

    async def state():
        pose = p.motion.pose
        return dict(head_pose=dict(z=pose.z, **{k: math.radians(getattr(pose, k)) for k in ("roll", "pitch", "yaw")}), body_yaw=math.radians(pose.body))

    async def read():
        return [dict(id=i, torque=power["on"], error=0) for i in range(10, 19)]

    async def mode(what):
        power["on"] = what == "enabled"
    for name, stand_in in dict(verified_state=state, read_motors=read, set_mode=mode).items():
        monkeypatch.setattr(hard, name, stand_in)
    return power, asyncio.create_task(hard.run())


@pytest.mark.parametrize("later", [10., hardware.HAT_S - .2])
def test_end_asks_for_the_hat_and_goes_on_when_it_is_taken_off(bank, virtual, monkeypatch, later):  # noqa: F811
    async def session():
        async with play(bank) as p:
            switch = wears(p)
            power, task = motors(p, monkeypatch)
            switch(True)
            await asyncio.sleep(6.)
            asyncio.get_running_loop().call_later(later, switch, False)
            how, why, took = await end(p)
            assert (how, why, power["on"]) == ("completed", None, False) and later + HANDS_S < took < later + 20
            assert len(told(p)) == 1 and p.motion.body.state == BodyState.ASLEEP
            task.cancel()

    virtual(session())


def test_end_with_the_hat_on_leaves_her_up_says_so_and_is_never_blocked_for_good(bank, virtual, monkeypatch):  # noqa: F811
    async def session():
        async with play(bank) as p:
            wears(p)(True)
            power, task = motors(p, monkeypatch)
            await asyncio.sleep(6.)
            how, why, took = await end(p)
            assert how == "failed" and power["on"] and took < hardware.HAT_S + 2 and "loopy end --bare" in why and "motors stay on" in why
            await asyncio.sleep(5.)
            assert p.host.runtime.snapshot.state == State.ASLEEP and p.motion.body.state == BodyState.HELD and not p.host.hardware.wake_blocked
            how, why, _ = await end(p, "release_all")  # and once more, still with the hat
            assert how == "failed" and power["on"]
            assert p.host.hardware.submit("look", "bare_head")["accepted"]  # somebody has looked, and the sensor is wrong
            how, why, took = await end(p)
            assert (how, why, power["on"]) == ("completed", None, False) and took < 20 and p.motion.body.state == BodyState.ASLEEP
            task.cancel()

    virtual(session())


def test_an_end_that_is_met_by_a_hat_on_her_way_down_says_so_at_once(bank, virtual, monkeypatch):  # noqa: F811
    async def session():
        async with play(bank) as p:
            switch = wears(p)
            power, task = motors(p, monkeypatch)
            await asyncio.sleep(2.)
            asyncio.get_running_loop().call_later(2., switch, True)
            how, why, took = await end(p)
            assert how == "failed" and why == hardware.HAT_ON and power["on"] and took < 4 and p.motion.body.state == BodyState.HELD
            task.cancel()

    virtual(session())


def test_a_hat_put_on_her_as_she_lies_there_is_in_nobodys_way(bank, virtual, monkeypatch):  # noqa: F811
    async def session():
        async with play(bank) as p:
            switch = wears(p)
            power, task = motors(p, monkeypatch)
            command(p.host, "sleep")
            await p.until(lambda: p.motion.body.state == BodyState.ASLEEP)
            switch(True)
            await asyncio.sleep(HANDS_S + 1.)
            how, why, took = await end(p)
            assert (how, why, power["on"]) == ("completed", None, False) and took < 5
            task.cancel()

    virtual(session())


def test_a_lost_link_and_a_hat_leave_her_up(bank, virtual):  # noqa: F811
    async def session():
        link = Link()
        async with play(bank, link=link, eyes=Eyes(), ears=Ears(), mind=LiveMind(Reader())) as p:
            switch = wears(p)
            switch(True)
            await asyncio.sleep(6.)
            command(p.host, "sleep")
            await asyncio.sleep(ASKS_S + 3.)
            assert p.motion.body.state == BodyState.HELD
            link.down = True
            await asyncio.sleep(8.)
            link.down = False
            await asyncio.sleep(25.)
            assert p.motion.enabled and p.motion.body.state == BodyState.HELD and p.motion.waits_for_hat
            since = p.host.clock()
            await asyncio.sleep(5.)
            assert np.ptp(p.robot.since(since), axis=0).max() < 1e-6
            link.down = True
            await asyncio.sleep(4.)
            switch(False)  # taken off while nobody could reach her
            await asyncio.sleep(8.)
            link.down = False
            await p.until(lambda: p.motion.body.state == BodyState.ASLEEP, 60.)

    virtual(session())


@pytest.mark.parametrize("busy", ["groove", "named", "robotics", "own"])
@pytest.mark.parametrize("moment", ["hands", "on", "taken", "sleep"])
def test_a_stop_is_a_stop_whatever_the_hat_does(bank, virtual, busy, moment):  # noqa: F811
    async def session():
        async with play(bank, eyes=Eyes(), ears=Song(), mind=LiveMind(Reader())) as p:
            switch = wears(p)
            if moment != "hands":
                switch(True)
                await asyncio.sleep(HANDS_S + .5)
            await set_off(p, busy)
            if moment in ("hands", "taken"):
                switch(moment == "hands")
            elif moment == "sleep":
                command(p.host, "sleep")
            await asyncio.sleep(.3)
            p.stop()
            stopped = p.host.clock()
            await asyncio.sleep(12.)
            rows = p.robot.since(stopped + .8)
            assert np.ptp(rows, axis=0).max() < 1e-6 and p.body.total_failures == 0

    virtual(session())


@pytest.mark.parametrize("before", [True, False])
@pytest.mark.parametrize("ask", [dict(perform=dict(steps=[dict(skill="freeze", for_s=30.)])), dict(hold_across_interruptions=True), "words"])
def test_whoever_is_told_to_be_still_while_hands_are_at_her_hat_stays_so_when_they_are_gone(bank, virtual, before, ask):  # noqa: F811
    async def session():
        async with play(bank, eyes=Eyes(), ears=Song(), mind=LiveMind(Reader())) as p:
            switch = wears(p)
            switch(True)
            await asyncio.sleep(HANDS_S + .5)
            await set_off(p, "groove")
            if before:
                switch(False)
                await asyncio.sleep(1.5)
            stopped = p.host.clock()
            if ask == "words":
                tell(p, "Stop!")
            else:
                assert p.ask(lease=40., **ask)["status"] == "accepted"
            if not before:
                await asyncio.sleep(1.5)
                switch(False)
            await asyncio.sleep(15.)
            assert np.ptp(p.robot.since(stopped + .9), axis=0).max() < 1e-6

    virtual(session())


def test_the_status_says_it_in_plain_words():
    runtime = dict(state="asleep", body=dict(state="held"), hat=dict(state="on", stays_up="She stays up and still because her hat is on."))
    text = play_message("status", dict(manager=dict(managed=True), runtime=runtime))
    assert "Her hat is on. She stays up and still because her hat is on." in text
    assert not hat_on(None) and not hat_on(runtime | dict(hat=dict(last_word="off", said_to_be_bare=False)))
    assert hat_on(dict(hat=dict(last_word="on", said_to_be_bare=False))) and not hat_on(dict(hat=dict(last_word="on", said_to_be_bare=True)))
    del runtime["hat"]
    assert "hat" not in play_message("status", dict(manager=dict(managed=True), runtime=runtime))
