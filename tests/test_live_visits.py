"""Whole short visits on virtual time: people who cross, leave, interrupt and ask, a camera that stalls and a reader that is late.

Everything between the senses and the motors is the real thing. Only the eyes, the ears and the words are made up.
"""

import asyncio
import json
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.contracts import sound_direction
from loopy.contracts.performance import Seen
from loopy.devices.devices import camera_capture
from loopy.judgment.lines import LineReader
from loopy.judgment.mind import LiveMind
from loopy.judgment.reaction import Reaction as Answer
from loopy.motion.body import BodyState
from loopy.motion.dance import SAID
from loopy.motion.motion_stream import MUSICAL, Beat
from loopy.perception.watching import Event
from tests.test_live_mind import Reader
from tests.test_live_play import Ears, Visit
from tests.test_live_scene import person
from tests.test_stream_body import (  # noqa: F401
    HEAD,
    ROLL,
    YAW,
    bank,
    command,
    play,
    virtual,
)

LATE_S = .43
TENDER = {"droop", "lean_in", "tilt", "nod", "bow"}


class Crowd:
    """Eyes that see ``people``: {track: bearing or ``path(t) -> dict``}, each in every picture."""

    def __init__(self, **people):
        self.people, self.born, self.told, self.fault, self.picture = people, {}, [], None, (0, 0., 0., ())

    def look(self):
        at = time.monotonic() - LATE_S
        self.born = {name: self.born.get(name, at) for name in self.people}
        shown = tuple(person(at, name, born=self.born[name], **(how(at) if callable(how) else dict(bearing=how + .1 * np.sin(40 * at))))
                      for name, how in self.people.items())
        self.picture = self.picture[0] + 1, at, 0., shown

    def events(self, since):
        return tuple(e for e in self.told if e.noticed > since)

    def forget(self, now):
        self.told, self.picture = [], (0, 0., 0., ())


@asynccontextmanager
async def visit(bank, eyes, *, reader=None, film=True, seed=0):  # noqa: F811
    mind, ears = LiveMind(reader or Reader(), seed=seed), Ears()

    async def filming():
        while film:
            eyes.look()
            await asyncio.sleep(1 / 15)

    camera = asyncio.create_task(filming())
    try:
        async with play(bank, eyes=eyes, ears=ears, mind=mind) as p:
            v = Visit(p, eyes, ears, mind)
            v.arrived, decide = [], mind.judge.__class__.decide

            def noted(judge, obs):
                out = decide(judge, obs)
                v.arrived += [(c.about, c.sure) for c in judge.cues if c.kind == "arrive"]
                return out

            mind.judge.__class__.decide = noted
            try:
                await asyncio.sleep(2.)
                yield p, v
            finally:
                mind.judge.__class__.decide = decide
            assert p.body.total_failures == 0 and p.body.mind is mind and len(p.robot.writers) == 1
    finally:
        camera.cancel()


def strength(p):
    return p.body.stream.mirror.strength


# Who is who


def test_two_people_who_cross_stay_two_and_loopy_stays_with_its_own(bank, virtual):  # noqa: F811
    async def run():
        begin = time.monotonic()

        def way(side):
            def path(at):
                u = np.clip((at - begin - 5) / 3, 0, 1)
                return dict(bearing=side * (8 - 32 * u) + .1 * np.sin(40 * at), roll=-side * 16 * np.sin(2 * np.pi * (at - begin) / 5) * (at > begin + 8))
            return path

        async with visit(bank, Crowd(p1=way(-1), p2=way(1))) as (p, v):
            v.mind.company.about = "p1"
            await v.say("Hello there, you.")  # at 12 degrees, where p2 is not yet far from p1
            who = v.mind.company.who
            await asyncio.sleep(12.)
            tracks, end = p.body._tracks(), {"p1": 24, "p2": -24}
            assert {name: round(tracks[name][1]) for name in end} == end
            assert v.mind.judge.read.watcher.names == dict(p1="p1", p2="p2") and v.mind.company.who == who
            assert p.motion.pose.yaw == pytest.approx(end[who], abs=8)
            since, tilt = time.monotonic() - 5, -1 if who == "p2" else 1
            t = np.array([x for x in p.robot.times if x >= since])
            them, us = tilt * np.sin(2 * np.pi * (t - begin) / 5), p.robot.since(since)[:, ROLL]
            assert max(np.corrcoef(them[:-k], us[k:])[0, 1] for k in range(10, 80, 5)) > .6  # and it goes with their head, not with the other's

    virtual(run())


@pytest.mark.parametrize("away_s,new", [(2.5, False), (15., True)])
def test_somebody_who_comes_back_after_a_real_absence_arrives_again(bank, virtual, away_s, new):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=10.)) as (p, v):
            await asyncio.sleep(2.)
            v.eyes.people = {}
            await asyncio.sleep(away_s)
            v.arrived.clear()
            back = time.monotonic()
            v.eyes.people = {"p2": lambda at: dict(bearing=10. + 12 * np.clip(1 - (at - back) / 1.5, 0, 1) ** 2)}  # the tracker has given them up in the meantime
            await asyncio.sleep(4.)
            names = v.mind.judge.read.watcher.names
            assert (names["p2"] == "p2") == new and bool([a for a in v.arrived if a[0] == "p2"]) == new, v.arrived
            mirror = p.body.stream.mirror
            assert v.mind.company.who == mirror.who == names["p2"] and set(mirror.people) == {mirror.who}

    virtual(run())


def test_turning_its_back_on_somebody_or_shutting_its_eyes_is_not_their_absence(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=10.)) as (p, v):
            v.eyes.fault = "EOFError"
            await asyncio.sleep(8.)
            v.eyes.fault, v.eyes.people = None, {"p2": 10.}  # five seconds are enough for the tracker to forget
            v.arrived.clear()
            await asyncio.sleep(4.)
            assert v.mind.judge.read.watcher.names["p2"] == "p1" and not v.arrived

    virtual(run())


def test_a_name_goes_to_that_person_or_system_2_hears_who_cannot_be_found(bank, virtual):  # noqa: F811
    async def run():
        near, far = dict(bearing=-32., head=(.80, .3, .92, .55)), dict(bearing=32., head=(.10, .3, .17, .44))
        async with visit(bank, Crowd(p1=lambda at: near, p2=lambda at: far)) as (p, v):
            assert p.motion.pose.yaw < -20  # the nearer one, of its own accord
            p.host.perception = SimpleNamespace(person_box=lambda name: dict(Ada=(.11, .31, .16, .43)).get(name))
            before, run = p.motion.pose.yaw, p.body.run
            said = p.perform(dict(skill="look", target="person", name="Bob"))
            assert (said["status"], said["result"]) == ("rejected", "Loopy cannot find Bob. Nothing queued.")
            await asyncio.sleep(1.)
            assert p.body.run is run is None and p.motion.pose.yaw == pytest.approx(before, abs=3)
            for name, yaw in (("Ada", 32), ("the person on the right", -32), ("the one on the left", 32)):
                assert p.perform(dict(skill="look", target="person", name=name))["status"] == "accepted"
                await asyncio.sleep(1.8)
                assert p.motion.pose.yaw == pytest.approx(yaw, abs=5), name

    virtual(run())


def tilting(bearing, roll=0., *begins, stay=1., **more):
    """Somebody there who tilts their head at each of these moments."""
    def path(at):
        return dict(bearing=bearing, roll=roll * sum(float(np.clip(min(at - t, t + .8 + stay - at) / .4, 0, 1)) for t in begins), **more)
    return path


@pytest.mark.parametrize("change", [.3, 1., 1.7])
def test_a_new_number_for_somebody_known_does_not_disturb_the_company(bank, virtual, change):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=-5.)) as (p, v):
            begin = time.monotonic() + 1.5
            v.eyes.people = {"p1": (path := tilting(-5., -12., begin, stay=3.5))}
            await asyncio.sleep(1.5 + change)
            v.eyes.people = {"p9": path}
            await asyncio.sleep(5.)
            rows, mirror = p.robot.since(begin)[:, ROLL], p.body.stream.mirror
            assert rows[70:210].max() < -5 and set(mirror.people) == {"p1"} == {mirror.who}, rows[70:210:10].round(1)

    virtual(run())


def test_a_real_newcomer_is_learned_anew_and_followed_too(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=lambda at: dict(bearing=-5., roll=9.))) as (p, v):  # who always holds it like that
            v.eyes.people = {}
            await asyncio.sleep(9.)
            begin = time.monotonic() + 5.
            v.eyes.people = {"p2": tilting(-5., 14., begin)}
            await asyncio.sleep(9.)
            rows, mirror = p.robot.since(begin)[:, ROLL], p.body.stream.mirror
            assert mirror.who == "p2" and rows[:140].max() > 6 and rows[:140].min() > -3, rows[:140:10].round(1)

    virtual(run())


@pytest.mark.parametrize("name, keep", [("the one on the right", []), ("right", ["gaze"]), ("left", []), ("Ada", [])])
def test_whoever_is_named_is_copied_and_nobody_else(bank, virtual, name, keep):  # noqa: F811
    """The other one has its company as it is asked. They tilt one after the other, each to a side of their own."""
    async def run():
        begin, side = time.monotonic() + 6., 1 if name == "left" else -1
        people = dict(p1=tilting(18., 15., begin + 3., head=(.10, .3, .22, .55)), p2=tilting(-18., -15., begin, head=(.80, .3, .92, .55)))
        async with visit(bank, Crowd(**people)) as (p, v):
            p.host.perception = SimpleNamespace(person_box=lambda name: dict(Ada=(.81, .31, .91, .54)).get(name))
            v.mind.company.about = "p1" if side < 0 else "p2"
            await asyncio.sleep(begin - 1. - time.monotonic())
            assert p.perform(dict(skill="copy_head", target="person", name=name, for_s=8), keep=keep)["status"] == "accepted"
            await asyncio.sleep(7.5)
            roll, first, second = p.robot.since(begin)[:, ROLL], slice(20, 130), slice(170, 280)
            theirs, others = (first, second) if side < 0 else (second, first)
            assert (side * roll[theirs]).max() > 8 and abs(roll[others]).max() < 3, roll[::20].round(1)
            assert keep or p.motion.pose.yaw == pytest.approx(18 * side, abs=5)

    virtual(run())


@pytest.mark.parametrize("away_s", [3., 8.])
@pytest.mark.parametrize("target", [dict(target="person", name="right"), dict(target="speaker"), {}])
def test_somebody_lost_while_loopy_copies_them_is_reported_once_and_waited_for(bank, virtual, target, away_s):  # noqa: F811
    async def run():
        begin = time.monotonic() + 5.
        back = begin + 1. + away_s
        stays, goes = tilting(4., 15., begin + 2., begin + 6., back + 4.), tilting(-14., -15., back + 1.)
        async with visit(bank, Crowd(p1=stays, p2=goes)) as (p, v):
            find = p.body.people.main
            p.body.people.main = lambda *a: "p2" if "p2" in v.eyes.people else find(*a)  # it is they who speak
            await asyncio.sleep(begin - .5 - time.monotonic())
            assert p.perform(dict(skill="copy_head", for_s=20, **target))["status"] == "accepted"
            await asyncio.sleep(1.5)
            del v.eyes.people["p2"]
            await asyncio.sleep(away_s)
            told = [e for e in p.events() if "out of sight" in str(e.get("reason"))]
            assert len(told) == 1 and "p2" not in str(told), told
            assert abs(p.robot.since(begin + 2.)[:, ROLL]).max() < 3  # whoever is left tilts, and nobody asked for that
            v.eyes.people["p5"] = goes
            await asyncio.sleep(8.)
            roll, known = p.robot.since(back)[:, ROLL], v.mind.judge.read.watcher.names["p5"] == "p2"
            assert known == (away_s < 5) and (roll.min() < -8) == known and roll.max() < 3 and p.body.stream.mirror.copying == "p2", roll[::20].round(1)

    virtual(run())


@pytest.mark.parametrize("skill", ["copy_head", "look"])
def test_somebody_who_sits_quite_still_under_a_new_number_is_not_out_of_sight(bank, virtual, skill):  # noqa: F811
    """Nothing new is told of a place where nobody moves, so the track they were first known by seemed to be long gone."""
    async def run():
        async with visit(bank, Crowd(p1=17., p2=-17.)) as (p, v):
            await asyncio.sleep(1.)
            steps = [dict(skill=skill, target="person", name="right", **({"for_s": 9} if skill == "copy_head" else {}))] + [dict(skill="listen", for_s=8), dict(skill="look", target="person", name="right")]
            assert p.perform(*steps)["status"] == "accepted"
            await asyncio.sleep(1.)
            del v.eyes.people["p2"]
            v.eyes.people["p5"] = lambda at: dict(bearing=-17.)
            await p.until(lambda: p.body.run is None)
            assert not p.events("error") and p.motion.pose.yaw == pytest.approx(-17, abs=4)

    virtual(run())


def test_asked_to_copy_with_nobody_there_it_says_so_and_waits(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=5.)) as (p, v):
            v.eyes.people = {}
            await asyncio.sleep(4.)
            since = time.monotonic()
            assert p.perform(dict(skill="copy_head", for_s=6))["status"] == "accepted"
            await asyncio.sleep(5.)
            told = [e for e in p.events() if "out of sight" in str(e.get("reason"))]
            assert len(told) == 1 and np.ptp(p.robot.since(since + .8)[:, HEAD], axis=0).max() < 4  # the torso may still come home

    virtual(run())


# Whom it is with


class Knows(Reader):
    KNOWN = Reader.KNOWN | {"Hi Loopy!": "hello", "Hi!": "hello", "Look at me!": "scold", "How was your day?": "ask", "Loopy, what do you think?": "call"}


class Diarizer:
    """Tells voices apart half a second late, as the real one does."""

    mode = "on"

    def __init__(self):
        self.spans = []

    def recent(self, now):
        late = now - .5
        return SimpleNamespace(spans=[SimpleNamespace(speaker=who, start=a, end=min(b, late)) for who, a, b in self.spans if a < late and b > now - 2.5])


async def says(p, v, words, bearing, voice="", seconds=1.6, ahead=False, late=0., turn="", before=""):
    """Somebody at ``bearing`` says something, and ``voice`` is what the diarizer calls them. The array often hears ``ahead`` of the head what is not,
    and tells where a sound was from the head as it stood then. A transcript is ``late``, and one ``turn`` of it may go on after what stood ``before``."""
    now, step, said, line = time.monotonic(), .1, words.split(), turn or f"u{time.monotonic()}"
    if p.host.hub.diarization is None:
        p.host.hub.diarization = Diarizer()
    if voice:
        p.host.hub.diarization.spans.append((voice, now, now + seconds))
    v.ears.talking = True
    for i in range(round(seconds / step)):
        await asyncio.sleep(step)
        p.policy.offer_direction(0. if ahead else bearing - p.body._turned(time.monotonic() - sound_direction.LATE_S)[-1], True)
        asyncio.get_running_loop().call_later(late, lambda n: p.policy.offer_words(line, " ".join([*before.split(), *said[:n]]), p.host.clock()), max(1, round((i + 1) * step / seconds * len(said))))
        await asyncio.sleep(0)
    v.ears.talking = False


class Told:
    """A keepsake that has been told these names: (name, where the face is, when that was)."""

    def __init__(self, *rows, hidden=(), dressed=()):
        self.rows, self.hidden, self.dressed = rows, hidden, dressed

    def named(self, now):
        return self.rows

    def hides(self, now, box, name=""):
        return box in self.hidden

    def numbered(self, now):
        return self.dressed


def company(p):
    """What System 2 is told about it."""
    return p.policy.shared_context(p.host.clock())["company"]


def toward(p, *where, since=0., within=9.):
    """Which of these bearings the head has pointed at, in turn, each time for half a second or more."""
    t, yaw, out = np.array(p.robot.times), np.array(p.robot.rows)[:, YAW], []
    for a in np.arange(since, t[-1] - .5, .1):
        now = yaw[(t >= a) & (t < a + .5)]
        for w in where:
            if len(now) and abs(now - w).max() < within and (not out or out[-1] != w):
                out.append(w)
    return out


@pytest.mark.parametrize("who, bearing, words", [
    ("left", 26., "the one on the left"), ("right", -26., "the one on the right"), ("middle", 2., "the one in the middle")])
def test_it_looks_at_whoever_is_chosen_and_stays_with_them(bank, virtual, who, bearing, words):  # noqa: F811
    async def run():
        begin = time.monotonic() + 7.
        people = {f"p{k}": tilting(b, 15 if b == bearing else -15, begin + (0 if b == bearing else 4)) for k, b in enumerate((26., 2., -26.), 1)}
        async with visit(bank, Crowd(**people), reader=Knows()) as (p, v):
            said = p.policy.follow(who)
            assert said == dict(status="set", result=f"She is with {words}, and stays with them.")
            asked = time.monotonic()
            await asyncio.sleep(1.8)
            assert p.motion.pose.yaw == pytest.approx(bearing, abs=5)
            await asyncio.sleep(16.)
            yaw, roll, mirror = p.robot.since(asked + 1.8)[:, YAW], p.robot.since(begin)[:, ROLL], p.body.stream.mirror
            assert abs(yaw - bearing).max() < 12, yaw[::50].round()  # nor does it look about by itself
            assert mirror.who == v.mind.company.who == v.mind.judge.whom.who == next(k for k, path in people.items() if path(0.)["bearing"] == bearing)
            assert roll[20:130].max() > 6 and roll[200:330].min() > -5, roll[::20].round()  # and it tilts with them, not with the others
            assert company(p) == dict(from_left=["the one on the left", "the one in the middle", "the one on the right"], following=words, because="asked to")

    virtual(run())


def test_a_choice_that_fits_nobody_or_two_is_refused_with_who_is_there(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=24., p2=0., p3=-24.), reader=Knows()) as (p, v):
            three, before = "In view, from the left: the one on the left and the one in the middle and the one on the right.", v.mind.judge.whom.asked
            assert p.policy.follow("speaker") == dict(status="rejected", result="It is not clear who said that. " + three)
            assert p.policy.follow("named", "Ada") == dict(status="rejected", result="No face here is known as Ada. " + three)
            await says(p, v, "Follow her please.", 24.)
            assert p.policy.follow("other") == dict(status="rejected", result="More than one person could be meant. " + three)
            v.eyes.people = {"p2": 0.}
            await asyncio.sleep(7.)
            assert p.policy.follow("left") == p.policy.follow("each") == dict(status="rejected", result="Only one person is in view.")
            assert p.policy.follow("speaker")["status"] == "set"  # there is nobody else
            v.eyes.people = {}
            await asyncio.sleep(7.)
            assert before is None and p.policy.follow("nearest") == dict(status="rejected", result="Nobody is in view.")

    virtual(run())


@pytest.mark.parametrize("asker, who, bearing", [(20., "speaker", 20.), (-20., "speaker", -20.), (20., "other", -20.), (-20., "other", 20.)])
def test_me_and_her_depend_on_who_says_it(bank, virtual, asker, who, bearing):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=20., p2=-20.), reader=Knows()) as (p, v):
            await says(p, v, "Follow me now, will you?" if who == "speaker" else "Follow her now, will you?", asker)
            await says(p, v, "Haha.", -asker, seconds=.8)  # and the other one speaks before System 2 has got so far
            assert p.policy.follow(who)["status"] == "set"
            await asyncio.sleep(1.8)
            assert p.motion.pose.yaw == pytest.approx(bearing, abs=5)

    virtual(run())


def test_whoever_greets_it_is_greeted_and_is_who_it_is_with(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=16., p2=-18.), reader=Knows()) as (p, v):
            await says(p, v, "How was your day?", 16.)
            await asyncio.sleep(3.)
            assert v.mind.judge.whom.who == "p1"
            hi = time.monotonic()
            await says(p, v, "Hi Loopy!", -18., seconds=.8)
            await asyncio.sleep(2.5)
            assert {"greet", "perk_up"} & {skill for _, skill in v.did(hi)} and p.motion.pose.yaw == pytest.approx(-18, abs=8)
            await asyncio.sleep(12.)
            mirror = p.body.stream.mirror
            assert v.mind.judge.whom.who == mirror.who == "p2" and p.motion.pose.yaw == pytest.approx(-18, abs=8)
            assert company(p) == dict(from_left=["the one on the left", "the one on the right"], following="the one on the right", because="own choice")

    virtual(run())


@pytest.mark.parametrize("gap", [-1.5, .3, 1.5])
@pytest.mark.parametrize("voices", [("", ""), ("D1-S1", "D1-S2")])
def test_somebody_who_comes_in_and_says_hello_is_heard_although_the_first_one_is_talking(bank, virtual, voices, gap):  # noqa: F811
    """The transcript is a second behind, so it told of the greeting when the ears had it down for the end of the first one's line."""
    async def run():
        async with visit(bank, Crowd(p1=14.), reader=Knows()) as (p, v):
            for _ in range(3):
                await says(p, v, "and then we went to the shop", 14., voices[0], late=1.)
                await asyncio.sleep(1.8)
            p.say("Oh", "nice")
            await asyncio.sleep(1.5)
            talks = asyncio.create_task(says(p, v, "and then there was all that business with the car", 14., voices[0], seconds=5., late=1.))
            await asyncio.sleep(1.5)
            v.eyes.people["p2"] = -24.
            await asyncio.sleep(3.5 + gap)
            hi = time.monotonic()
            await says(p, v, "Hi Loopy!", -24., voices[1], seconds=.8, late=1.)
            await talks
            await asyncio.sleep(3.5)
            assert v.mind.judge.whom.who == "p2" and p.motion.pose.yaw == pytest.approx(-24, abs=8) and {"greet", "perk_up"} & {skill for _, skill in v.did(hi)}

    virtual(run())


def test_a_second_track_of_somebody_who_says_hello_is_no_newcomer(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=14.), reader=Knows()) as (p, v):
            await says(p, v, "and then we went to the shop", 14.)
            await asyncio.sleep(1.5)
            v.eyes.people["p2"] = 16.  # the tracker sees them twice for a moment
            await asyncio.sleep(1.)
            await says(p, v, "Hi Loopy!", 14., seconds=.8)
            await asyncio.sleep(1.)
            del v.eyes.people["p2"]
            await asyncio.sleep(1.)
            assert v.mind.judge.whom.who == "p1" and p.motion.pose.yaw == pytest.approx(14, abs=5)

    virtual(run())


def test_the_other_one_gets_a_greeting_and_it_returns_to_whom_it_stays_with(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=18., p2=-18.), reader=Knows()) as (p, v):
            await says(p, v, "Stay with me.", 18.)
            assert p.policy.follow("speaker")["status"] == "set"
            await asyncio.sleep(3.)
            since = time.monotonic()
            await says(p, v, "The weather has been so nice lately.", -18.)  # nothing it has to turn for
            await asyncio.sleep(2.)
            assert toward(p, 18, -18, since=since) == [18]
            hi = time.monotonic()
            await says(p, v, "Hi Loopy!", -18., seconds=.8)
            await asyncio.sleep(8.)
            assert toward(p, 18, -18, since=hi)[-2:] == [-18, 18] and {"greet", "perk_up"} & {skill for _, skill in v.did(hi)}
            assert v.mind.judge.whom.who == v.mind.company.who == "p1"

    virtual(run())


def test_it_does_not_look_to_and_fro_between_two_who_talk_to_each_other(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=16., p2=-16.), reader=Knows()) as (p, v):
            await says(p, v, "How was your day?", 16.)
            await asyncio.sleep(1.)
            begin = time.monotonic()
            for _ in range(4):
                await says(p, v, "and then we went to the shop", -16.)
                await asyncio.sleep(.6)
                await says(p, v, "did you get the bread there", 16.)
                await asyncio.sleep(.6)
            assert toward(p, 16, -16, since=begin) == [16] and v.mind.judge.whom.who == "p1"
            await says(p, v, "Loopy, what do you think?", -16.)
            await asyncio.sleep(1.5)
            assert v.mind.judge.whom.who == "p2" and p.motion.pose.yaw == pytest.approx(-16, abs=8)

    virtual(run())


@pytest.mark.parametrize("names", [("p1", "p2"), ("p7", "p8")])
def test_the_choice_stays_with_the_person_who_changes_seats(bank, virtual, names):  # noqa: F811
    """They cross in front of it, and the tracker may lose both behind one another and count anew."""
    async def run():
        async with visit(bank, Crowd(p1=20., p2=-20.), reader=Knows()) as (p, v):
            assert p.policy.follow("left")["status"] == "set"
            await asyncio.sleep(2.)
            begin = time.monotonic()

            def way(side):
                return lambda at: dict(bearing=side * (20 - 40 * float(np.clip((at - begin) / 3, 0, 1))) + .1 * np.sin(40 * at), **({} if side > 0 else dict(head=(.42, .34, .52, .52))))
            v.eyes.people = {"p1": way(1), "p2": way(-1)}
            await asyncio.sleep(2.2)
            v.eyes.people = dict(zip(names, (way(1), way(-1)), strict=True))
            await asyncio.sleep(8.)
            assert v.mind.judge.whom.who == v.mind.company.who == p.body.stream.mirror.who == "p1"
            assert p.motion.pose.yaw == pytest.approx(-20, abs=6)

    virtual(run())


def test_a_face_it_has_met_settles_who_is_who(bank, virtual):  # noqa: F811
    """While its eyes are shut they change places, and the tracks with them. Ada's face is recognised, and nobody has met the other one."""
    async def run():
        boxes, left, right = {}, dict(bearing=22., head=(.2, .3, .3, .5)), dict(bearing=-22., head=(.7, .3, .8, .5))
        async with visit(bank, Crowd(p1=lambda at: left, p2=lambda at: right), reader=Knows()) as (p, v):
            p.host.perception = SimpleNamespace(person_box=lambda name: boxes.get(name) and boxes[name][0], met=lambda: [(name, box, at) for name, (box, at) in boxes.items()])
            assert p.policy.follow("named", "Ada")["status"] == "rejected"
            boxes["Ada"] = left["head"], 1.
            await asyncio.sleep(.5)
            assert p.policy.follow("named", "ada") == dict(status="set", result="She is with Ada, and stays with them.")
            await asyncio.sleep(2.)
            assert p.motion.pose.yaw == pytest.approx(22, abs=6) and company(p)["from_left"] == ["Ada", "the one on the right"]
            boxes["Ada"] = right["head"], 3.
            await asyncio.sleep(1.)
            assert v.mind.judge.whom.who == "p1" and p.motion.pose.yaw == pytest.approx(22, abs=6)  # one look may be mistaken
            boxes["Ada"] = right["head"], 5.
            await asyncio.sleep(2.)
            assert p.motion.pose.yaw == pytest.approx(-22, abs=6) and company(p)["from_left"] == ["the one on the left", "Ada"]
            v.eyes.people = {"p1": lambda at: left}
            await asyncio.sleep(16.)
            assert company(p)["following"] == "Ada, out of sight. Waiting where they were"
            v.eyes.people["p9"] = lambda at: right  # a stranger, as far as anybody knows
            await asyncio.sleep(1.)
            assert v.mind.judge.read.watcher.names["p9"] == "p9"
            boxes["Ada"] = right["head"], 9.
            await asyncio.sleep(1.)
            assert company(p)["following"] == "Ada" and v.mind.company.who == "p1"
            p.host.keepsake = Told(("Grace", left["head"], 3.))  # somebody has said her name
            await asyncio.sleep(.5)
            assert company(p)["from_left"] == ["Grace", "Ada"] and p.policy.follow("named", "Grace")["result"] == "She is with Grace, and stays with them."
            boxes.clear()
            p.host.keepsake = None
            p.body.forget_names()
            await asyncio.sleep(.5)
            assert company(p) == dict(from_left=["the one on the left", "the one on the right"], following="the one on the left", because="asked to")

    virtual(run())


def test_who_somebody_is_is_told_again_after_a_lost_link(bank, virtual):  # noqa: F811
    """A name that somebody has said is told once, and her judgment begins anew with every wake."""
    async def run():
        async with visit(bank, Crowd(p1=8.), reader=Knows()) as (p, v):
            p.host.keepsake = Told(("Ada", v.eyes.picture[3][0].head, 3.))
            await asyncio.sleep(1.5)
            assert company(p)["from_left"] == ["Ada"]
            p.body.wake(p.host.clock(), again=True)
            await asyncio.sleep(2.5)
            assert company(p)["from_left"] == ["Ada"]

    virtual(run())


def test_the_last_name_that_is_said_counts_and_nobody_is_named_who_wants_to_be_forgotten(bank, virtual):  # noqa: F811
    """Names are misheard, and corrected a few seconds later."""
    async def run():
        left, right = dict(bearing=22., head=(.2, .3, .3, .5)), dict(bearing=-22., head=(.7, .3, .8, .5))
        async with visit(bank, Crowd(p1=lambda at: left, p2=lambda at: right), reader=Knows()) as (p, v):
            for told, names in ((("Ava", left["head"], 1.), ["Ava", "the one on the right"]), (("Ada", left["head"], 2.), ["Ada", "the one on the right"]),
                                (("Ada", right["head"], 3.), ["the one on the left", "Ada"])):
                p.host.keepsake = Told(told)
                await asyncio.sleep(.5)
                assert company(p)["from_left"] == names and v.mind.judge.read.watcher.names == dict(p1="p1", p2="p2")
            p.host.perception = SimpleNamespace(met=lambda: [("Grace", left["head"], 4.)], person_box=lambda name: None)
            p.host.faces = SimpleNamespace(met=lambda: [("Bea", right["head"], 4.)])  # the gallery on this computer
            p.host.keepsake = Told(hidden=(left["head"],))
            p.body.forget_names()
            await asyncio.sleep(.5)
            assert company(p)["from_left"] == ["the one on the left", "Bea"]

    virtual(run())


@pytest.mark.parametrize("how", ["face", "said"])
def test_a_choice_stays_with_somebody_who_is_recognised_only_afterwards(bank, virtual, how):  # noqa: F811
    async def run():
        left, right, known = dict(bearing=22., head=(.2, .3, .3, .5)), dict(bearing=-22., head=(.7, .3, .8, .5)), []
        async with visit(bank, Crowd(p1=lambda at: left, p2=lambda at: right), reader=Knows()) as (p, v):
            def meet(at):
                p.host.keepsake = Told(*[("Ada", left["head"], at)] * (how == "said"))
                known[:] = [("Ada", left["head"], at)] * (how == "face")
            p.host.perception = SimpleNamespace(met=lambda: known, person_box=lambda name: None)
            meet(1.)
            await says(p, v, "How was your day?", 22., "D1-S1")
            await asyncio.sleep(2.)
            p.host.keepsake, known[:] = None, []
            del v.eyes.people["p1"]
            await asyncio.sleep(30.)
            v.eyes.people["p7"] = lambda at: left  # back after a while, and nobody knows them yet
            await asyncio.sleep(1.5)
            await says(p, v, "Stay with me.", 22., "D1-S2")
            assert p.policy.follow("speaker")["status"] == "set" and v.mind.judge.whom.who == "p7"
            meet(50.)
            await asyncio.sleep(1.)
            assert v.mind.judge.whom.who == v.mind.judge.read.watcher.names["p7"] == "p1" and company(p)["following"] == "Ada"
            assert v.mind.judge.read.watcher.whose.owner("D1-S2") in ("", "p1") and p.motion.pose.yaw == pytest.approx(22, abs=6)

    virtual(run())


@pytest.mark.parametrize("away_s", [10., 45.])
def test_whoever_was_chosen_is_waited_for_where_they_were_and_then_let_go(bank, virtual, away_s):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=20., p2=-24.), reader=Knows()) as (p, v):
            assert p.policy.follow("right")["status"] == "set"
            await asyncio.sleep(2.)
            del v.eyes.people["p2"]
            gone, told = time.monotonic(), []
            while time.monotonic() < gone + away_s:
                await asyncio.sleep(.5)
                if (now := company(p)["following"]) not in told[-1:]:
                    told.append(now)
            assert told[:2] == ["the one on the right", "whoever was chosen, out of sight. Waiting where they were"]
            assert abs(p.robot.since(gone)[:750, YAW] + 24).max() < 12
            v.eyes.people["p6"] = lambda at: dict(bearing=-31.)  # back, a little to one side and under another number
            await asyncio.sleep(2.)
            if away_s < 20:
                assert company(p) == dict(from_left=["the one on the left", "the one on the right"], following="the one on the right", because="asked to")
                assert p.motion.pose.yaw == pytest.approx(-31, abs=6) and v.mind.company.who == "p2"
            else:
                assert len(told) == 3 and company(p)["because"] == "own choice" and v.mind.judge.whom.asked is None

    virtual(run())


@pytest.mark.parametrize("number", [2, 3])
def test_somebody_else_who_sits_down_in_the_place_of_whoever_was_chosen_is_not_them(bank, virtual, number):  # noqa: F811
    async def run():
        left, right = dict(bearing=22., head=(.2, .3, .3, .5)), dict(bearing=-22., head=(.7, .3, .8, .5))
        async with visit(bank, Crowd(p1=lambda at: left, p2=lambda at: right), reader=Knows()) as (p, v):
            p.host.keepsake = Told(dressed=((1, left["head"]), (2, right["head"])))
            assert p.policy.follow("right")["status"] == "set"
            await asyncio.sleep(2.)
            del v.eyes.people["p2"]
            p.host.keepsake = Told(dressed=((1, left["head"]),))
            await asyncio.sleep(9.)
            v.eyes.people["p8"] = lambda at: right
            await asyncio.sleep(2.)
            p.host.keepsake = Told(dressed=((1, left["head"]), (number, right["head"])))  # it takes a while to see what they wear
            await asyncio.sleep(1.)
            assert company(p)["following"] == ("the one on the right" if number == 2 else "whoever was chosen, out of sight. Waiting where they were")
            await asyncio.sleep(20.)
            assert company(p)["because"] == ("asked to" if number == 2 else "own choice")
            assert v.mind.judge.read.watcher.names["p8"] == ("p2" if number == 2 else "p8'")

    virtual(run())


def test_it_follows_whoever_talks_or_each_in_turn_until_told_to_choose_itself(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=22., p2=-22.), reader=Knows()) as (p, v):
            assert p.policy.follow("each")["result"] == "She looks at each of the 2 in turn."
            since = time.monotonic()
            await asyncio.sleep(21.)
            assert len(toward(p, 22, -22, since=since)) >= 4 and company(p)["because"] == "asked to take turns"
            assert p.policy.follow("talking")["status"] == "set"
            for bearing in (22, -22, 22):
                await says(p, v, "and then we went to the shop and got some bread", bearing, seconds=2.4)
                await asyncio.sleep(.8)
                assert p.motion.pose.yaw == pytest.approx(bearing, abs=8)
            assert p.policy.follow("by_itself") == dict(status="set", result="Loopy chooses for herself again.") and v.mind.judge.whom.asked is None
            assert p.policy.follow("right", for_s=4)["status"] == "set"
            await asyncio.sleep(5.)
            assert company(p)["because"] == "own choice"
            assert p.policy.follow("each")["status"] == "set"
            await asyncio.sleep(2.)
            p.policy.offer_words("enough", "Stop!", p.host.clock())  # there is no other end to it
            await asyncio.sleep(.5)
            since = time.monotonic()
            await asyncio.sleep(7.)
            assert np.ptp(p.robot.since(since)[:, HEAD], axis=0).max() < .5 and company(p)["because"] == "own choice"

    virtual(run())


def test_a_voice_is_known_by_its_sound_when_the_microphones_say_ahead(bank, virtual):  # noqa: F811
    """Two distinct speakers share an apparent bearing. A firm command should switch the tracked face."""
    async def run():
        async with visit(bank, Crowd(p1=6.), reader=Knows()) as (p, v):
            for _ in range(4):
                await says(p, v, "What color is the moon?", 6., "D7-S1", ahead=True)
                await asyncio.sleep(1.)
            v.eyes.people["p2"] = -34.
            await asyncio.sleep(3.)
            await says(p, v, "What color is the moon?", 6., "D7-S1", ahead=True)
            p.say("Oh", "it", "was", "fine")
            await asyncio.sleep(3.)
            asked = time.monotonic()
            await says(p, v, "Loopy, look at me now!", -34., "D7-S2", ahead=True)
            await asyncio.sleep(1.5)
            assert v.mind.judge.whom.who == "p2" and p.motion.pose.yaw == pytest.approx(-34, abs=8)
            assert not {"flinch", "freeze", "sulk"} & {skill for _, skill in v.did(asked)}, v.did(asked)
            p.say("Here", "I", "am")
            await asyncio.sleep(2.5)
            await says(p, v, "thanks for turning around", -34., "D7-S2", ahead=True)
            assert v.mind.judge.whom.who == "p2" and v.mind.judge.read.watcher.whose.owner("D7-S2") == "p2"
            assert p.policy.follow("right")["status"] == "set"
            del v.eyes.people["p2"]
            await asyncio.sleep(9.)
            v.eyes.people["p6"] = 34.  # they have walked round, and nothing but their voice tells who that is
            await asyncio.sleep(2.)
            assert company(p)["following"].startswith("whoever was chosen, out of sight")
            await says(p, v, "so what were we talking about", 34., "D7-S2", ahead=True)
            await asyncio.sleep(2.)
            assert v.mind.judge.read.watcher.names["p6"] == "p2" and p.motion.pose.yaw == pytest.approx(34, abs=8)

    virtual(run())


def test_a_choice_ends_a_hold_and_waits_for_a_performance(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=20., p2=-20.), reader=Knows()) as (p, v):
            p.stop()
            await asyncio.sleep(5.)
            assert p.policy.follow("left")["status"] == "set"
            await asyncio.sleep(1.8)
            assert p.motion.pose.yaw == pytest.approx(20, abs=5)
            assert p.perform(dict(skill="look", target="direction", name="ahead", hold_s=3))["status"] == "accepted"
            await asyncio.sleep(1.)
            run = p.body.run
            assert p.policy.follow("right")["status"] == "set" and p.body.run is run
            await p.until(lambda: p.body.run is None)
            await asyncio.sleep(1.5)
            assert run.outcome == "finished" and p.motion.pose.yaw == pytest.approx(-20, abs=5)
            p.policy.offer_words("stop", "Stop!", p.host.clock())
            assert p.policy.follow("left")["status"] == "rejected"  # it was asked for before that

    virtual(run())


# Orders, and when they end


@pytest.mark.parametrize("words", ["Stop!", "Stop dancing!"])
def test_a_stop_ends_its_own_dance_for_as_long_as_the_song_lasts(bank, virtual, words):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=10.), reader=Knows()) as (p, v):
            def plays(on):
                v.ears.beat = lambda now: Beat(.5 * np.ceil(now / .5), .5, sure=.9) if on else None
                v.ears.found = [Seen("music_start" if on else "music_stop", time.monotonic())]
            plays(True)
            await asyncio.sleep(6.)
            assert p.doing in MUSICAL
            p.policy.offer_words("enough", words, p.host.clock())
            await asyncio.sleep(.7)
            since = time.monotonic()
            await asyncio.sleep(15.)
            assert np.ptp(p.robot.since(since)[:, HEAD], axis=0).max() < .5
            await asyncio.sleep(15.)
            assert not MUSICAL & {skill for _, skill in v.did(since)} and abs(p.motion.pose.yaw - 10) < 12  # it looks at them again, and does not dance
            plays(False)
            await asyncio.sleep(8.)
            plays(True)
            await asyncio.sleep(6.)
            assert p.doing in MUSICAL  # to the next song it does
            p.policy.offer_words("again", words, p.host.clock())
            await asyncio.sleep(1.)
            p.policy.offer_words("on", "You can dance again.", p.host.clock())
            await asyncio.sleep(4.)
            assert p.doing in MUSICAL
            p.policy.offer_words("enough of it", words, p.host.clock())
            await asyncio.sleep(5.)
            assert p.perform(dict(skill="groove", for_s=2))["status"] == "accepted"  # and asking for a dance says as much
            await asyncio.sleep(8.)
            assert p.body.run is None and p.doing in MUSICAL

    virtual(run())


def test_an_interruption_in_the_middle_of_a_sentence_stops_the_body_and_nothing_after_it(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=12.)) as (p, v):
            assert strength(p) > .5
            p.perform(dict(skill="groove", for_s=30), dict(skill="startle", when="word", word="three"))
            run = p.body.run
            p.say("one", "two", "three", "four")
            await asyncio.sleep(.7)
            p.host.runtime.interrupt()
            cut = time.monotonic()
            await asyncio.sleep(.6)
            assert run.outcome == "interrupted" and p.body.run is None and p.doing != "groove"
            await asyncio.sleep(1.)
            assert strength(p) > .5 and not p.body.stream.stopped and p.motion.pose.yaw == pytest.approx(12, abs=4)
            await v.say("My grandmother died this morning.")
            await asyncio.sleep(3.)
            assert TENDER & {skill for _, skill in v.did(cut)}, v.did(cut)

    virtual(run())


@pytest.mark.parametrize("end", ["release", "lease"])
def test_a_stop_lasts_as_long_as_somebody_asked_for_it_and_no_longer(bank, virtual, end):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=lambda at: dict(bearing=12., roll=16 * np.sin(2 * at)))) as (p, v):
            p.ask("Hold your head still.", hold_across_interruptions=True, lease=6.)
            asked = time.monotonic()
            await asyncio.sleep(1.)
            settled = time.monotonic()
            p.host.runtime.interrupt()  # talking to it does not end a hold
            await asyncio.sleep(3.)
            assert np.ptp(p.robot.since(settled)[:, HEAD], axis=0).max() < .01 and strength(p) == 0 and not v.did(asked)
            if end == "release":
                p.ask("Resume.", purpose="release")
            else:
                await asyncio.sleep(asked + 6.3 - time.monotonic())
            free = time.monotonic()
            await asyncio.sleep(1.)
            assert strength(p) > .5 and p.motion.pose.yaw == pytest.approx(12, abs=4)
            await asyncio.sleep(3.)
            assert np.ptp(p.robot.since(free)[:, ROLL]) > 5  # and it goes with their head again

    virtual(run())


def test_a_pose_a_performance_held_is_let_go_with_it_and_never_held_into_the_next_day(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=12.)) as (p, v):
            for release in (True, False):
                assert p.perform(dict(skill="hold", for_s=20))["status"] == "accepted"
                await asyncio.sleep(1.)
                assert all(p.body.stream.holding)
                p.stop()
                await asyncio.sleep(.5)
                if release:
                    p.ask("Resume.", purpose="release")
                    await asyncio.sleep(1.)
                    assert not any(p.body.stream.holding) and strength(p) > .5
            assert command(p.host, "sleep")["accepted"]
            await p.until(lambda: p.motion.body.state == BodyState.ASLEEP and p.host.runtime.snapshot.resources_closed)
            v.eyes.people = {"p2": -25.}
            await p.wake()
            woke = time.monotonic()
            await asyncio.sleep(4.)
            assert not p.body.stream._held().any() and p.motion.pose.yaw == pytest.approx(-25, abs=4) and np.ptp(p.robot.since(woke)[:, YAW]) > 15
            assert set(p.body.stream.mirror.people) == {"p2"}  # nor does it remember how somebody held their head yesterday

    virtual(run())


def test_after_a_look_it_was_asked_for_it_comes_back_to_its_visitor(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=9.)) as (p, v):
            p.perform(dict(skill="look", target="direction", name="left"))
            await asyncio.sleep(2.5)
            assert p.motion.pose.yaw > 30
            await asyncio.sleep(4.)
            assert p.motion.pose.yaw == pytest.approx(9, abs=4)

    virtual(run())


def test_it_leaves_its_daydream_when_somebody_wants_to_be_looked_at(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=9.)) as (p, v):
            await p.until(lambda: p.doing == "daydream", limit=400)
            await asyncio.sleep(1.5)
            assert abs(p.motion.pose.yaw - 9) > 10
            p.ask("Look at me.", purpose="release", focus="speaker")
            await asyncio.sleep(1.5)
            assert p.motion.pose.yaw == pytest.approx(9, abs=4)

    virtual(run())


# Its own voice and words


def test_it_never_turns_to_its_own_voice(bank, virtual):  # noqa: F811
    async def run():
        async with play(bank) as p:
            await asyncio.sleep(.6)
            for _ in range(2):  # the first time it goes on speaking, the second it has begun again
                p.say("Well", "well", at=.1, gap=.5)
                await asyncio.sleep(.3)
                for _ in range(5):
                    p.policy.offer_direction(28. - p.motion.pose.yaw, True)
                    await asyncio.sleep(.1)
                await asyncio.sleep(.9)
            p.ask("Look at me.", purpose="release", focus="speaker")
            await asyncio.sleep(1.5)
            assert abs(p.motion.pose.yaw) < 5

    virtual(run())


@pytest.mark.parametrize("first,then,said", [("no", "now", ["now"]), ("boo", "boo!", ["boo"]), ("Don", "Don't go", ["don't", "go"]), ("well", "well", ["well"])])
def test_a_word_counts_once_and_when_it_is_whole(bank, virtual, first, then, said):  # noqa: F811
    async def run():
        async with play(bank) as p:
            told, notice = [], p.body._notice
            p.body._notice = lambda now: told.extend(seen := notice(now)) or seen
            marked, start = p.policy.marked_playback, p.host.clock() + .1
            for text in (first, then):
                marked.words("t", text)
                marked.receive("t", 19200)
                marked.schedule("t", start if text is first else start + .4, 9600)
                await asyncio.sleep(.4)
            await asyncio.sleep(1.5)
            assert [e.text for e in told if e.kind == "word"] == said
            assert all(e.at < start + .45 for e in told if e.kind == "word")  # by the time it sounded, however late it was sure

    virtual(run())


# What the eyes and the reader give


def test_a_nod_that_goes_on_is_known_for_as_long_as_it_goes_on(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=12.)) as (p, v):
            begin = p.host.clock()
            assert p.perform(dict(skill="nod", count=1), rules=[dict(when="wave", skill="giggle")])["status"] == "accepted"
            for kind in ("nod", "wave"):
                begin = p.host.clock()
                for k in range(1, 6):
                    v.eyes.told = [Event(begin - .5, begin + k, begin + .2, "p1", kind, k, 12., .9)]
                    await asyncio.sleep(1.)
                scene = v.mind.scene.at(p.host.clock(), (0., 0.), (.4, .4, .5))
                assert ("nodding" if kind == "nod" else "a raised hand moving side to side, 10 turns") in scene.sights[0].signs
            assert len([e for e in p.events("start") if e["movement"] == "giggle"]) == 1  # and a rule hears of one wave once

    virtual(run())


class Film:
    """A camera on Loopy's head, the reader of its pictures and eyes that find one still person in them, at ``bearing`` in the room."""

    def __init__(self, bearing=10.):
        self.bearing, self.fault, self.picture, self.running, self.frozen = bearing, None, (0, 0., 0., ()), True, None
        self.poses, self.number = deque(maxlen=400), 0

    def get_frame(self):
        if not self.running:
            return None
        self.number += 1
        then = next((yaw for t, yaw in self.poses if t >= time.monotonic() - LATE_S), self.poses[-1][1])
        shown = self.frozen if self.frozen is not None else np.full((180, 320, 3), self.number % 251, np.uint8), then
        self.last = shown
        self.shown = shown[1]  # where the camera pointed
        return shown[0].copy()

    def freeze(self):
        self.frozen = self.last

    def offer_frame(self, frame, *, received_at, sequence, pose, taken_at):
        off = self.bearing - self.shown  # from the middle of the picture
        self.picture = self.picture[0] + 1, taken_at, pose[2], (person(taken_at, born=1000., bearing=off + pose[2]),)

    def events(self, since):
        return ()

    def forget(self, now):
        self.picture = 0, 0., 0., ()


@pytest.mark.parametrize("camera", ["stalls", "freezes"])
def test_a_camera_that_stalls_or_freezes_moves_nobody(bank, virtual, camera):  # noqa: F811
    async def run():
        film, places = Film(), []
        async with visit(bank, film, film=False) as (p, v):
            p.policy.camera_lag = SimpleNamespace(value=LATE_S, observe=lambda *_: None, fit=lambda *_: None)

            async def poses():
                while True:
                    film.poses.append((time.monotonic(), p.motion.pose.yaw))
                    places.extend(q.bearing for q in film.picture[3])
                    await asyncio.sleep(.02)

            hub = SimpleNamespace(latest_video=SimpleNamespace(captured_at=1e9), withdraw_camera=lambda why: print(why))
            tasks = [asyncio.create_task(x) for x in (poses(), camera_capture(film, hub, p.motion, body_policy=p.policy, fps=15))]
            try:
                await asyncio.sleep(3.)
                assert p.motion.pose.yaw == pytest.approx(10, abs=3)
                if camera == "stalls":
                    film.running = False
                else:
                    film.freeze()
                places.clear()
                p.perform(dict(skill="look", target="direction", name="right", speed="fast"))
                await asyncio.sleep(1.)
                film.running = True
                await asyncio.sleep(1.)
                assert p.motion.pose.yaw < -20 and places
                assert max(abs(x - 10) for x in places) < 2, (min(places), max(places))
            finally:
                for task in tasks:
                    task.cancel()

    virtual(run())


class LateReader(LineReader):
    """The real reader, whose worker needs a while to start and to think."""

    def __init__(self, ready_s, think_s=.05):
        super().__init__(None, None)
        self.ready_s, self.think_s, self.asked = ready_s, think_s, []

    async def _open(self):
        await asyncio.sleep(self.ready_s)
        self.names, self.process, self.fault = [("room", "bad_news"), ("room", "chat"), ("loopy", "plain")], SimpleNamespace(stdin=self, stdout=self), None

    async def _kill(self):
        self.process = None

    def write(self, data):
        self.texts = json.loads(data)["texts"]
        self.asked += self.texts

    async def drain(self):
        pass

    async def readline(self):
        await asyncio.sleep(self.think_s)
        return json.dumps(dict(p=[[.95, .05, 1.] if "died" in t else [.05, .95, 1.] for t in self.texts])).encode()


def test_a_line_said_while_the_reader_was_starting_is_still_understood(bank, virtual):  # noqa: F811
    async def run():
        reader = LateReader(8.)
        await reader.start()
        async with visit(bank, Crowd(p1=12.), reader=reader) as (p, v):
            since = p.host.clock()
            await v.say("My grandmother died this morning.")
            assert reader.fault == "starting" and not reader.asked
            await asyncio.sleep(6.)
            assert reader.asked.count("room: My grandmother died this morning.") == 1
            assert TENDER & {skill for _, skill in v.did(since)}, v.did(since)
        await reader.close()

    virtual(run())


def test_what_was_being_read_when_it_fell_asleep_is_nothing_to_the_next_day(bank, virtual):  # noqa: F811
    async def run():
        reader = LateReader(0., think_s=1.5)
        await reader.start()
        async with visit(bank, Crowd(p1=12.), reader=reader) as (p, v):
            for text in ("My grandmother died this morning.", "What a beautiful morning."):  # each the first thing said that day
                v.mind.wake(p.host.clock())
                v.mind.scene.words(p.host.clock(), text, text)
                await asyncio.sleep(.5)
            assert reader.asked == ["room: My grandmother died this morning. ..."]  # and it is still thinking about it
            acts = set()
            for _ in range(60):
                await asyncio.sleep(.1)
                acts |= {line["act"] for line in v.mind.meanings.lines.values()}
            assert acts == {"", "chat"} and reader.asked[-1] == "room: What a beautiful morning."
        await reader.close()

    virtual(run())


def test_a_bang_heard_before_an_interruption_is_not_answered_after_it(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=12.)) as (p, v):
            v.ears.found = [Seen("bang", p.host.clock() - .45)]
            await asyncio.sleep(.2)
            v.mind.judge.later = "a matter", None  # an answer waits for its moment
            p.host.runtime.interrupt()
            assert v.mind.judge.later is None

    virtual(run())


def test_a_dance_is_told_by_the_name_of_its_move(bank, virtual):  # noqa: F811
    """To "what was that move?" Loopy answered "the tempo changed", because that was all it had been told."""
    async def run():
        async with visit(bank, Crowd(p1=10.), reader=Knows()) as (p, v):
            v.ears.beat = lambda now: Beat(.5 * np.ceil(now / .5), .5, sure=.9)
            v.ears.found = [Seen("music_start", time.monotonic())]
            words = set()
            for _ in range(40):
                await asyncio.sleep(.5)
                words.add(p.policy.shared_context(p.host.clock()).get("dancing"))
            told = [e for e in p.events("start") if e.get("doing") in MUSICAL]
            assert told and all(e["note"] in {words for _, words in SAID} for e in told)
            assert len(words - {None}) >= 2 and p.doing in MUSICAL

    virtual(run())


@pytest.mark.parametrize("about, bearing", [("sound", -40.), ("sound", -11.), ("aside~9", -14.), ("sound and a tilt", -40.)])
def test_with_an_answer_on_its_way_no_look_at_something_else_lasts(bank, virtual, about, bearing):  # noqa: F811
    """An answer is for whoever asked, and not for the wall where the noise was."""
    async def run():
        turned = {}
        for speaks in (False, True):
            async with visit(bank, Crowd(p1=5.), seed=2) as (p, v):
                now, reaction = p.host.clock(), Answer("start", "look", about.split()[0], bearing, "curious", .6)
                v.mind.pastime.tracks["aside~9"] = now - v.mind.began, -14., -5.
                await asyncio.sleep(.1)
                assert p.body.react(now, reaction)
                v.mind.took(now, reaction)
                await asyncio.sleep(.5)
                if "tilt" in about:  # it wonders what that was, and that is about nobody
                    tilt = Answer("start", "tilt", mood="curious", hold_s=2.)
                    assert p.body.react(p.host.clock(), tilt)
                    v.mind.took(p.host.clock(), tilt)
                if speaks:
                    p.say("It", "is", "about", "half", "past", "four.", at=.45, gap=.3)
                    await asyncio.sleep(.2)  # she knows that she is about to speak before it sounds
                    assert v.mind.judge.read.watcher.answers and not p.motion.expression.env.is_speaking(p.host.clock())
                await asyncio.sleep(.7 if speaks else .9)
                turned[speaks] = p.motion.pose.yaw
        assert turned[False] < .7 * bearing and turned[True] > turned[False] + 9, turned

    virtual(run())


@pytest.mark.parametrize("seen_before", [False, True])
def test_whoever_asks_her_from_the_side_is_looked_at_while_she_answers(bank, virtual, seen_before):  # noqa: F811
    """Also when she has been with somebody else before: her first word must not turn her back to them."""
    async def run():
        eyes, half = Crowd(p1=10., p2=-65.), [33.]
        async with visit(bank, eyes, reader=Knows(), film=False) as (p, v):
            async def film():  # sees whoever is in view, as the camera on her head does
                while True:
                    eyes.look()
                    n, at, yaw, shown = eyes.picture
                    eyes.picture = n, at, yaw, tuple(replace(who, contact=3., mouth=.2 if who.id == "p1" else 1.3) for who in shown if abs(who.bearing - p.motion.pose.yaw) < half[0])
                    await asyncio.sleep(1 / 15)
            camera = asyncio.create_task(film())
            await asyncio.sleep(2.)
            half[0] = 180. if seen_before else 33.
            await asyncio.sleep(2.)
            half[0] = 33.
            await asyncio.sleep(3.)
            await says(p, v, "Hi Loopy!", 10., late=.6)
            await asyncio.sleep(4.)
            assert abs(p.motion.pose.yaw - 10) < 5
            await says(p, v, "Loopy, what do you think?", -65., seconds=1.8, late=.6)
            await asyncio.sleep(1.)
            p.say("I", "think", "that", "is", "fine.", at=.4)
            await asyncio.sleep(2.2)
            assert p.motion.pose.yaw < -35
            camera.cancel()

    virtual(run())


@pytest.mark.parametrize("words", ["Loopy, say hi to my friends.", "Loopy, look at me!"])
def test_friends_on_a_screen_get_a_glance_while_she_is_shown_to_them_and_are_not_followed(bank, virtual, words):  # noqa: F811
    async def run():
        eyes = Crowd(p1=8.)
        eyes.on_screen, eyes.closer = lambda now: ((-22., -4.), (-30., -4.)), False
        async with visit(bank, eyes, reader=Knows()) as (p, v):
            assert not eyes.closer and "on_a_screen" not in v.mind.company_for_system_2()  # a picture on a wall is nobody
            shown, since = "friends" in words, p.host.clock()
            await says(p, v, words, 8., late=1.4)
            await asyncio.sleep(8.)
            yaw = p.robot.since(since)[:, YAW]
            glances = [x for x in p.body.looks if x["why"] == "people on a screen"]
            assert eyes.closer == shown == (yaw.min() < -8) == (len(glances) == 1), (yaw.min(), glances)
            assert v.mind.company_for_system_2().get("on_a_screen", 0) == 2 * shown
            assert v.mind.company.who == v.mind.judge.whom.who == "p1" and abs(yaw[-50:] - 8).max() < 8  # and she stays with whoever shows her

    virtual(run())


def test_the_status_counts_people_and_not_the_tracks_they_have_had(bank, virtual):  # noqa: F811
    """One person alone may have had several tracks in the last twelve seconds."""
    async def run():
        async with visit(bank, Crowd(p1=5.)) as (p, v):
            for k in range(2, 5):
                v.eyes.people = {f"p{k}": 5. + k}
                await asyncio.sleep(1.5)
            said = v.mind.status()
            assert (said["people"], said["tracks"]) == (1, 4), said

    virtual(run())


class Rude(Knows):
    KNOWN = Knows.KNOWN | {"Buzz off, Loopy": "goodbye", "Bye, Loopy, see you at the regatta": "goodbye", "Loopy!": "call", "Sorry, Loopy": "sorry"}  # as the reader took it


def beside(p, since, bearing, *, within=14.):
    """Seconds since then in which the head did not point at somebody there."""
    t, yaw = np.array(p.robot.times), np.array(p.robot.rows)[:, YAW]
    return (t[(t >= since) & (abs(yaw - bearing) > within)] - since).round(1)


@pytest.mark.parametrize("people, other", [(dict(p1=-50., p2=-3.), -3.), (dict(p1=-20.), 5.), (dict(p1=18., p2=26.), -7.)])
def test_told_to_get_lost_she_turns_away_from_them_for_a_while(bank, virtual, people, other):  # noqa: F811
    """After a sharp word of theirs and a curt word of her own she must not stand there and look at them."""
    async def run():
        async with visit(bank, Crowd(**people), reader=Rude()) as (p, v):
            them = people["p1"]
            await says(p, v, "How was your day?", them, "D1-S1")
            await asyncio.sleep(.6)
            p.say("Long.")
            await asyncio.sleep(4.)
            since, there = time.monotonic(), max(-43., them)  # as far as her neck goes
            await says(p, v, "Buzz off, Loopy", them, "D1-S1", seconds=1.2, late=.7)
            await asyncio.sleep(1.4)
            p.say("Suit", "yourself.")
            await asyncio.sleep(12.)
            away, t, yaw = beside(p, since, there), np.array(p.robot.times) - since, np.array(p.robot.rows)[:, YAW]
            away = away[away > 1.2]  # their words come with a delay, and until then she may finish what she was at
            assert 1.5 < away[0] < 4. and 7. < away[-1] < 11. and len(away) > 4.5 * 50, away[::25]
            assert abs(yaw[(t > 5) & (t < 7.5)] - other).max() < 8, yaw[(t > 5) & (t < 7.5)][::25]  # to whoever else is there, or past them
            did = [skill for _, skill in v.did(since)]
            assert "sulk" in did and did[-1] in ("forgive", "peek") and "farewell" not in did  # and she looks back at them in the end
            assert abs(yaw[-50:] - there).max() < 8

    virtual(run())


@pytest.mark.parametrize("words, after, back", [("Loopy!", 4.5, 3.5), ("Sorry, Loopy", 4.5, 3.5), ("so I went to the harbour and got some rope for us", 3., 5.)])
def test_her_name_or_a_kind_word_ends_a_huff(bank, virtual, words, after, back):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=-20.), reader=Rude()) as (p, v):
            since = time.monotonic()
            await says(p, v, "Go away, Loopy", -20., "D1-S1", seconds=1.2, late=.7)
            await asyncio.sleep(after)
            assert p.motion.pose.yaw > 0  # she shows a shoulder
            await says(p, v, words, -20., "D1-S1", seconds=.8, late=.7)
            await asyncio.sleep(back)
            assert p.motion.pose.yaw == pytest.approx(-20, abs=6) and time.monotonic() - since < 11 and p.robot is not None

    virtual(run())


@pytest.mark.parametrize("first, hers, huffs", [("Bye, Loopy, see you at the regatta", "Goodbye, then.", False), ("We need the harp today", "Goodbye, then.", True), ("We need the harp today", "Then have it.", False)])
def test_her_own_curt_goodbye_is_meant_unless_somebody_has_taken_their_leave(bank, virtual, first, hers, huffs):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=-20.), reader=Rude()) as (p, v):
            await says(p, v, "How was your day?", -20., "D1-S1")
            await asyncio.sleep(3.)
            since = time.monotonic()
            await says(p, v, first, -20., "D1-S1", seconds=1.2, late=.7)
            await asyncio.sleep(1.2)
            p.say(*hers.split())
            await asyncio.sleep(14.)
            assert ("sulk" in [skill for _, skill in v.did(since)]) == huffs == bool(len(beside(p, since, -20.)))

    virtual(run())


@pytest.mark.parametrize("after", [.8, 1.2])
def test_a_kind_goodbye_whose_words_come_late_ends_in_no_huff(bank, virtual, after):  # noqa: F811
    """A transcript has a word 1.4 s after it was said, and by then she has begun to answer."""
    async def run():
        async with visit(bank, Crowd(p1=-20.), reader=Rude()) as (p, v):
            await says(p, v, "How was your day?", -20., "D1-S1")
            await asyncio.sleep(3.)
            since = time.monotonic()
            await says(p, v, "Bye, Loopy, see you at the regatta", -20., "D1-S1", seconds=1.4, late=1.5)
            await asyncio.sleep(after)
            p.say("Goodbye,", "then.")
            await asyncio.sleep(10.)
            assert {"farewell", "follow"} & (did := {skill for _, skill in v.did(since)}) and "sulk" not in did and not len(beside(p, since, -20.))

    virtual(run())


@pytest.mark.parametrize("hers", ["Goodbye, then.", "Suit yourself."])
def test_no_word_of_her_own_takes_her_out_of_a_dance(bank, virtual, hers):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=8.), reader=Knows()) as (p, v):
            v.ears.beat = lambda now: Beat(.5 * np.ceil(now / .5), .5, sure=.9)
            v.ears.found = [Seen("music_start", time.monotonic())]
            await asyncio.sleep(9.)
            before = len(v.mind.log.issued)
            p.say(*hers.split())
            await asyncio.sleep(8.)
            assert {(r["phase"], r["skill"]) for r in v.mind.log.issued[before:]} <= {("continue", "groove"), ("revise", "groove")}

    virtual(run())


@pytest.mark.parametrize("stopped", [False, True])
def test_when_she_says_that_she_looks_at_somebody_she_does_or_is_told_that_she_does_not(bank, virtual, stopped):  # noqa: F811
    """What she says of her own eyes has to come true, or her voice hears that it has not."""
    async def run():
        async with visit(bank, Crowd(p1=-28., p2=10.), reader=Knows()) as (p, v):
            await says(p, v, "How was your day?", 10., "D1-S2")
            await asyncio.sleep(3.)
            await says(p, v, "You never salute me, do you", -28., "D1-S1")
            v.mind.judge.whom.go("p2", 0.)  # as if the other one had said it
            await asyncio.sleep(1.)
            v.mind.judge.whom.go("p2", 0.)
            if stopped:
                p.policy.keep_still(p.host.clock())
            before = p.motion.pose.yaw
            assert not v.mind.promised(p.host.clock())
            p.say("I’m", "facing", "you", "right", "now.")
            told = []
            for _ in range(60):
                await asyncio.sleep(.1)
                told += [text for text in [v.mind.promised(p.host.clock())] if text and text not in told]
            if stopped:
                assert p.motion.pose.yaw == pytest.approx(before, abs=2) and told == [
                    "You said that you're looking at the one on the right, and you aren't. You're looking at the one on the left, and the one on the right is to your right. Turn there, or own up."]
            else:
                assert p.motion.pose.yaw == pytest.approx(-28, abs=5) and told == ["You're looking at the one on the right now, as you said."]
                await asyncio.sleep(4.)
                assert p.motion.pose.yaw == pytest.approx(-28, abs=5)  # and it is still true a while later

    virtual(run())
