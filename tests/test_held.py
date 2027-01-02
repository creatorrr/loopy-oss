"""She knows that somebody has her in their hands: from their words and an alarm until she can feel that she stands. On the pretended robot, with virtual time."""

import asyncio
import json
import math
from contextlib import asynccontextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.judgment.mood import Mood
from loopy.judgment.pastime import Pastime
from loopy.judgment.reaction import Reaction
from loopy.motion.body import Pose
from loopy.motion.requests import compile_request
from loopy.motion.stream_body import ASKED_FOR, BY_HERSELF, FIRST_DPS
from loopy.perception import held
from loopy.perception.held import LETS_GO_S, STANDS_S, Held, carries, puts_down
from loopy.runtime.arguments import parser, validate_args
from tests.test_look_around import Room, room_play
from tests.test_stops import tell
from tests.test_stream_body import (  # noqa: F401
    BODY,
    PITCH,
    YAW,
    bank,
    play,
    virtual,
)

BIAS = .21, -.11, -.02  # what the chip tells by itself on the real robot, in degrees a second


def spin(t, sway=0., shakes=0., rng=None):
    """What the gyroscope tells at ``t``: hands that sway by about so many degrees a second, and a head that shakes by so much while it moves."""
    rng = rng or np.random
    hands = sway * np.array([math.sin(2.1 * t) + .6 * math.sin(5.3 * t + 1), math.sin(1.7 * t + 2) + .5 * math.sin(6.1 * t), .7 * math.sin(2.9 * t)])
    return dict(gyroscope=np.radians(hands + BIAS + rng.normal(0, .06, 3) + shakes * rng.normal(0, 1, 3)).tolist(), accelerometer=[0., 0., 9.81], quaternion=[1., 0., 0., 0.])


# What is said.

@pytest.mark.parametrize("words", [
    "Will you sink if I carry you, or float", "We moved you past the buoy", "Okay, up I carry you.", "I'm gonna pick you up like a trumpet", "let me move you up to the gulls", "Loopy, I'll carry you to the lighthouse",
    "Don't fret, now we raise you up the mast", "Soon I'll be moving you to the crow's nest", "The crane is lifting you", "We'll be holding you above the fog", "Can I pick up Loopy?", "Now you sail in my hands", "I'm taking you to the harbour", "why don't I hold you like a bagpipe"])
def test_words_about_holding_her(words):
    assert carries(words) and not puts_down(words)


@pytest.mark.parametrize("words", ["I am setting you on the ledge", "I am setting you on the ledgeWould you not budge an inch", "Okay, let me put you down gently, buoy", "I'll put you on the piano", "putting you back with the geese now"])
def test_words_about_putting_her_down(words):
    assert puts_down(words)


@pytest.mark.parametrize("words", ["Move your head a little", "Hold on", "Hold that pose", "I'm not going to move you", "I would never pick you up", "I'm moving house", "Can you move?", "How are you holding up?",
                                   "I was moved by that", "Do you want me to put you down?", "Should I put you down?", "I put it down"])
def test_words_about_something_else(words):
    assert not puts_down(words) and not carries(words)


# What she makes of it.

def spoken(*lines, at=0.):
    knows = Held()
    for i, line in enumerate(lines):
        knows.hear(at + i, ("told", i), line)
    return knows


def test_it_takes_words_and_an_alarm():
    knows = Held()
    knows.alarm(10.)
    knows.alarm(14.)  # which may have been her own dance
    assert not knows.on
    knows = spoken("Will you sink if I carry you")
    assert not knows.on
    knows.alarm(41.5, free=False)  # a song plays, and she has danced to it
    assert not knows.on
    knows.alarm(41.5)
    assert knows.on and knows.since == 41.5 and not knows.down(41.5)
    knows = spoken("Will you sink if I carry you")
    knows.alarm(61.)  # that was a minute ago
    assert not knows.on
    knows.hear(64., ("told", 9), "Up I carry you")  # but whoever lifts her first and then says so
    assert knows.on


def test_words_that_it_does_not_know_count_once_somebody_has_understood_them():
    """"Up you go", for which there is the quick decision."""
    knows = spoken("Up you go")
    knows.alarm(1.)
    assert not knows.on
    knows.meant(1.4, "takes", .5)  # she was lifted while it was being understood
    assert knows.on and not knows.down(1.4)
    knows.meant(20., "puts_down", 19.)
    assert knows.down(20.)
    knows = Held()
    knows.meant(1., "takes", .2)
    assert not knows.on  # words alone lift nobody
    knows.alarm(30., free=False)
    assert not knows.on  # nor does her own dance
    knows.alarm(31.)
    assert knows.on
    knows = Held()
    knows.meant(1., "takes", .2)
    knows.alarm(62.)  # that was more than a minute ago
    assert not knows.on


def test_a_line_that_grows_or_is_written_down_twice_says_it_once():
    knows = Held()
    for i, words in enumerate(("Up", "Up I carry", "Up I carry you", "Up I carry you. Ahoy", "Up I carry you. Ahoy there")):
        knows.hear(float(i), ("told", 1), words)
    assert knows.carry_at == 2.


def lives(knows, start, seconds, sway, still=lambda t: True, seed=0, every=.03):
    rng, t = np.random.default_rng(seed), start
    while t < start + seconds and knows.on:
        rests = still(t)
        knows.step(t, rests)
        knows.feel(t, spin(t, sway, 0. if rests else 3., rng))
        t += every
    return t


@pytest.mark.parametrize("seed", range(5))
def test_it_ends_when_she_stands_and_not_before(seed):
    knows = spoken("Up I carry you")
    knows.alarm(1.)
    assert lives(knows, 1., 60., .5, seed=seed) > 60. and knows.on and knows.sways > .25  # calm hands. Most sway by more
    since = lives(knows, 61., 60., 0., seed=seed)
    assert not knows.on and since - 61. < STANDS_S + .5 and "stands" in knows.ended


def test_while_she_moves_nothing_can_be_told_and_a_link_that_stands_still_is_no_desk():
    knows = spoken("Up I carry you")
    knows.alarm(1.)
    assert lives(knows, 1., 30., 0., still=lambda t: False) > 30. and knows.on and knows.sways is None
    same = spin(31., 0.)
    for i in range(400):
        knows.step(31. + .03 * i, True)
        knows.feel(31. + .03 * i, same)
    assert knows.on


def test_a_knock_at_the_desk_does_not_keep_her_from_standing():
    knows, rng = spoken("Up I carry you"), np.random.default_rng(1)
    knows.alarm(1.)
    t = 1.
    while t < 7. and knows.on:
        knows.step(t, True)
        knows.feel(t, spin(t, 0., 12. if 3. < t < 3.08 else 0., rng))
        t += .03
    assert not knows.on


def test_with_nothing_felt_for_long_she_lets_go_of_it_and_says_so(caplog):
    knows = spoken("Up I carry you")
    knows.alarm(1.)
    with caplog.at_level("INFO"):
        knows.step(121., False)  # calm hands may give no alarm for so long
        assert knows.on
        knows.step(2. + LETS_GO_S, False)
    assert not knows.on and "nothing was felt of any hands" in caplog.text


def test_putting_her_down_counts_until_she_stands_or_somebody_thinks_better_of_it():
    knows = spoken("Up I carry you")
    knows.alarm(1.)
    knows.hear(10., ("told", 5), "I am setting you on the ledge")
    assert knows.down(10.) and knows.down(40.) and not knows.down(51.)
    knows.hear(12., ("told", 6), "no wait, let me hold you for one more song")
    assert not knows.down(12.)


# What her body does.

@asynccontextmanager
async def carried(clips, *, mode="on", awake=12.):
    async with room_play(clips, Room(cup=(20., 4.)), awake=awake) as s:
        s.body, s.hands = s.p.body, Held(mode)
        s.body.hands, s.sway, s.alarm, s.rng = s.hands, 0., False, np.random.default_rng(3)

        def feel(*_):
            alarm, s.alarm = s.alarm, False
            return alarm
        s.lookout.balance = SimpleNamespace(feel=feel)

        async def sensor():
            while True:
                await asyncio.sleep(.03)
                now = s.p.host.clock()
                v = s.p.motion.vel
                shakes = 1.5 if max(abs(getattr(v, f)) for f in ("roll", "pitch", "yaw", "body")) + 1000 * abs(v.z) > .05 else 0.
                s.lookout.feel(now, spin(now, s.sway, shakes, s.rng))
        task = asyncio.create_task(sensor())

        async def lift():
            tell(s.p, "Up I carry you", quick=False)
            await asyncio.sleep(1.)
            s.sway, s.alarm = .6, True
            await s.p.until(lambda: s.hands.on, 1.)
            await asyncio.sleep(1.)
        s.lift = lift
        try:
            yield s
        finally:
            task.cancel()
        assert s.body.total_failures == 0 and len(s.p.robot.writers) == 1


def notes(s, kind):
    return [json.loads(text) for text, how in s.p.host.provider.told if f'"kind":"{kind}"' in text and not how["response"]]


def rates(rows):
    return abs(np.diff(rows, axis=0)).max(0) * 50


def test_in_somebodys_hands_her_torso_stays_and_the_rest_of_her_lives(bank, virtual):  # noqa: F811
    async def session():
        async with carried(bank) as s:
            p = s.p
            await asyncio.sleep(2.)
            p.ask(movement="look_left", degrees=40, endpoint="hold")
            await asyncio.sleep(6.)
            await s.lift()
            since, torso = p.host.clock(), p.motion.pose.body
            assert s.body.taken and s.body.run is None and abs(torso) > 5.
            await asyncio.sleep(60.)
            rows = p.robot.since(since)
            assert s.hands.on and np.ptp(rows[:, BODY]) < .01
            assert abs(rows[-500:, YAW] - torso).max() < BY_HERSELF[0] + 8. and rates(rows)[YAW] < 45.
            assert np.ptp(rows[:, 8]) > .0005 and np.ptp(rows[:, 4:6], axis=0).min() > 4.  # she breathes, and an ear twitches
            still = abs(np.diff(rows[:, :9] * [1, 1, 1, 1, 1, 1, 1000, 1000, 1000], axis=0)).max(1) < .001
            assert .01 < still.mean() < .5  # only now and then does she rest to feel whether she stands
            assert len(notes(s, "held")) == 1 and not notes(s, "moved")
            assert s.body.mind.pastime.kind == ""

            s.sway = 0.  # nobody has said a word about it
            began = p.host.clock()
            await p.until(lambda: not s.hands.on, 30.)
            assert p.host.clock() - began < 20. and not s.body.taken
            await asyncio.sleep(3.)
            [told] = notes(s, "moved")
            assert "stand again, facing the way you did before" in told["what"]

    virtual(session())


def test_her_first_turn_after_it_is_slow_and_the_next_is_not(bank, virtual):  # noqa: F811
    async def session():
        async with carried(bank) as s:
            p = s.p
            await s.lift()
            s.sway = 0.
            await p.until(lambda: not s.hands.on, 30.)
            for slow in (True, False):
                since = p.host.clock()
                p.perform(dict(skill="look", target="direction", name="left" if slow else "right", size="maximum", for_s=5.))
                await asyncio.sleep(6.)
                p.perform(dict(skill="look", target="direction", name="left" if slow else "right", size="maximum", for_s=5.))
                await asyncio.sleep(6.)
                rows = p.robot.since(since)
                assert np.ptp(rows[:, BODY]) > 8., np.ptp(rows[:, BODY])
                assert (rates(rows)[BODY] < FIRST_DPS + 1.) == slow, rates(rows)
    virtual(session())


def test_putting_her_down_makes_her_still_until_she_stands(bank, virtual):  # noqa: F811
    async def session():
        async with carried(bank) as s:
            p = s.p
            await s.lift()
            await asyncio.sleep(5.)
            tell(p, "I am setting you on the ledge", quick=False)
            await asyncio.sleep(1.)
            since = p.host.clock()
            with pytest.raises(AssertionError):
                assert p.ask(movement="look_right", degrees=20, endpoint="hold")["status"] == "accepted"
            await asyncio.sleep(9.)
            s.alarm, s.sway = True, 0.
            assert np.ptp(p.robot.since(since), axis=0).max() < .01 and s.hands.on
            await p.until(lambda: not s.hands.on, 8.)
            since = p.host.clock()
            await asyncio.sleep(6.)
            assert np.ptp(p.robot.since(since), axis=0)[:3].max() > .2  # and then she is alive again
    virtual(session())


def test_asked_for_looks_go_forty_degrees_and_slowly_and_nobody_dances(bank, virtual):  # noqa: F811
    async def session():
        async with carried(bank) as s:
            p = s.p
            await s.lift()
            torso, since = p.motion.pose.body, p.host.clock()
            assert p.ask(movement="look_right", degrees=60, endpoint="hold")["status"] == "accepted"
            await asyncio.sleep(6.)
            rows = p.robot.since(since)
            assert rows[:, YAW].min() > torso - ASKED_FOR[0] - 5. and rows[-1, YAW] < torso - 20. and rates(rows)[YAW] < ASKED_FOR[1] + 2., (rows[:, YAW].min(), rates(rows))
            assert np.ptp(rows[:, BODY]) < .01
            for ask in (dict(perform=dict(steps=[dict(skill="groove", target="speaker", for_s=5.)])),):
                assert p.ask(**ask)["status"] != "accepted"
            tell(p, "Dance!", quick=False)
            await asyncio.sleep(2.)
            assert p.doing != "groove" and p.doing != "headbang"
            since = p.host.clock()
            assert p.ask(look_around=dict(part="all", pace="quick"))["status"] == "accepted"
            await asyncio.sleep(25.)
            rows = p.robot.since(since)
            assert np.ptp(rows[:, BODY]) < .01 and np.ptp(rows[:, YAW]) > 40. and rates(rows)[YAW] < ASKED_FOR[1] + 6., rates(rows)
    virtual(session())


def test_her_own_dance_and_a_song_are_nobodys_hands(bank, virtual):  # noqa: F811
    async def session():
        async with carried(bank) as s:
            p, words = s.p, "Up I carry you"
            for i, during in enumerate(("dance", "just after", "song", "")):
                tell(p, words + " now" * i, quick=False)
                if during in ("dance", "just after"):
                    p.perform(dict(skill="groove", target="speaker", for_s=4.))
                    await asyncio.sleep(3. if during == "dance" else 5.5)
                s.body.music = during == "song"
                s.alarm = True
                await asyncio.sleep(.1)
                assert s.hands.on == (not during), during
                await asyncio.sleep(6.)
                s.body.music = False
    virtual(session())


def test_a_stop_and_a_new_day_count_there_as_ever(bank, virtual):  # noqa: F811
    async def session():
        async with carried(bank) as s:
            p = s.p
            await s.lift()
            tell(p, "Freeze!", quick=False)
            await asyncio.sleep(1.)
            since = p.host.clock()
            await asyncio.sleep(8.)
            assert np.ptp(p.robot.since(since), axis=0).max() < .01 and s.hands.on and s.hands.sways > .25
            tell(p, "Okay, you can move again", quick=False)
            await asyncio.sleep(9.)
            assert np.ptp(p.robot.since(since + 10.), axis=0)[8] > .0005
            s.body.wake(p.host.clock())
            assert not s.body.taken and not s.hands.on
    virtual(session())


def test_what_she_would_do_by_herself_is_less_there(bank, virtual):  # noqa: F811
    async def session():
        async with carried(bank) as s:
            p = s.p
            await s.lift()
            for skill in ("startle", "sulk", "daydream", "groove"):
                assert s.body._in_hands(Reaction("start", skill, "", None)) is None
            assert s.body._in_hands(Reaction("start", "nod", "", 10.)).bearing == 10.
            behind = s.body._in_hands(Reaction("start", "double_take", "", -150.))
            assert (behind.skill, behind.bearing) == ("look", None)
            assert not s.body.seek(p.host.clock(), (1., -150., ""), asked=True)
            assert not s.body.stream.reflex(p.host.clock(), "start")
    virtual(session())


def test_the_net_turn_is_told_once(bank, virtual):  # noqa: F811
    async def session():
        async with carried(bank) as s:
            await s.lift()
            for by in (25., 15., -5., 30., -25., -10., -15.):  # to and fro, as hands do
                s.lookout._stands(by, s.p.host.clock())
            assert not notes(s, "moved")
            s.sway = 0.
            await s.p.until(lambda: not s.hands.on, 30.)
            await asyncio.sleep(13.)
            [told] = notes(s, "moved")
            assert "about 15 degrees to your left" in told["what"]
            s.lookout._stands(30., s.p.host.clock())
            assert len(notes(s, "moved")) == 2  # and from then on as ever
    virtual(session())


@pytest.mark.parametrize("mode", [None, "log"])
def test_off_and_log_move_and_say_nothing_else(bank, virtual, mode, caplog):  # noqa: F811
    async def session():
        async with carried(bank, mode=mode or "log") as s:
            if mode is None:
                s.body.hands = None
            tell(s.p, "Up I carry you", quick=False)
            await asyncio.sleep(1.)
            s.alarm = True
            await asyncio.sleep(10.)
            assert not s.body.taken and s.body.stream.leash is None and s.body.stream.torso_dps is None and not s.body.stream.holding.any() and not notes(s, "held")
            assert s.hands.on == (mode == "log") and ("hands" in s.body.status(s.p.host.clock())) == (mode == "log")
            return np.array(s.p.robot.rows)
    if mode is None:
        virtual(session())
    else:
        with caplog.at_level("INFO"):
            virtual(session())
        assert "in somebody's hands" in caplog.text


def test_held_is_not_alone():
    mood, pastime = Mood(), Pastime()
    mood.touch(1., None, dict(alone=.9))
    assert mood.at(1.).pleased < 0 and mood.at(1.).because == "alone"
    mood.carried = True
    assert mood.at(2.).because != "alone"
    mood.touch(3., None, dict(alone=.9))
    assert mood.at(3.).because != "alone" and mood.at(3.).pleased >= 0
    quiet = SimpleNamespace(stays=False, met=0., held=False, then=None, tender=None, sorrow=0., hurt=0., speaking=False, spoken_to=None)
    assert not pastime._busy(quiet)
    pastime.carried = True
    assert pastime._busy(quiet)


def test_a_named_look_from_somebodys_hands_leaves_the_torso_where_it_is(bank, virtual):  # noqa: F811
    async def session():
        async with play(bank) as p:
            origin, check = Pose(yaw=-10., body=-10., pitch=-5.), p.policy._rehearsal()
            for movement, sign in (("look_left", 1), ("look_right", -1)):
                poses = compile_request(dict(movement=movement, degrees=60, endpoint="hold"), origin, check, None, ASKED_FOR)
                rows = np.array([(q.yaw, q.body) for q in poses])
                assert np.ptp(rows[:, 1]) == 0. and 20. < sign * (rows[-1, 0] + 10.) <= 40.01 and abs(np.diff(rows[:, 0])).max() * 50 < 25.5
    virtual(session())


# What is written down of it, whatever the switch says.

def test_every_reading_is_kept(tmp_path):
    from loopy.recording.session_recorder import SessionRecorder
    recorder = SessionRecorder(tmp_path)
    recorder._feel((SimpleNamespace(balance=SimpleNamespace(last=(5., 10., .01, 3.))), 5., spin(5.)), {}, None)
    recorder._feel((SimpleNamespace(), 5.1, None), {}, None)  # a Lite has none
    recorder.close()
    [row] = map(json.loads, (tmp_path / "motion_sensor.jsonl").read_text().splitlines())
    assert row["t"] == 5. and len(row["gyroscope"]) == len(row["accelerometer"]) == 3 and row["head"] == [10., .01, 3.]


def test_the_switch():
    assert parser().parse_args([]).held == "auto"
    with pytest.raises(ValueError, match="--held needs"):
        validate_args(parser().parse_args(["--held", "on"]))
    assert held.LETS_GO_S > 120.
