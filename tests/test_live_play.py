"""Play as a whole on virtual time, with live eyes, ears, words and Loopy's own judgment, and nobody asking for anything."""

import asyncio
import math
import time
from collections import namedtuple
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.contracts.performance import Seen
from loopy.judgment.mind import LiveMind
from loopy.judgment.pastime import TALKED_S
from loopy.judgment.reaction import Reaction
from loopy.judgment.rules import BY_ITSELF
from loopy.judgment.with_whom import KEEPS
from loopy.motion.dance import DANCES, Beat
from loopy.perception.curios import Spot
from loopy.perception.watching import Event
from loopy.sound.room import Hark, Named, RoomEars, Voice
from tests.test_live_mind import Reader
from tests.test_live_scene import AHEAD, MODES, person
from tests.test_stream_body import (  # noqa: F401
    HEAD,
    ROLL,
    YAW,
    bank,
    play,
    virtual,
)


class Eyes:
    """One person, whose head does ``path(t)``, seen 0.43 s late."""

    def __init__(self, bearing=12.):
        self.fault, self.picture, self.told, self.bearing, self.path, self.here, self.born = None, (0, 0., 0., ()), [], bearing, lambda t: {}, True, None

    def look(self):
        now, at = time.monotonic(), time.monotonic() - .43
        self.born = self.born or at
        people = (person(at, born=self.born, bearing=self.bearing + .1 * np.sin(40 * at), **self.path(at)),) if self.here else ()
        self.picture = self.picture[0] + 1, at, 0., people
        return now

    def events(self, since):
        return tuple(e for e in self.told if e.noticed > since)

    def forget(self, now):
        self.told = []


Line = namedtuple("Line", "key began words over ended")  # as ``sound.words`` has it


class Ears:
    reports, fault, taps = ("bang", "clap", "music_start", "music_stop", "silence"), None, ()

    def __init__(self):
        self.found, self.named, self.talking = [], [], False

    def beat(self, now):
        return None

    def heard(self, now):
        found, self.found = self.found, []
        return found

    def harks(self):
        return [Hark(time.monotonic() - .39, -20. if self.talking else -55., .9 * self.talking, 0.)]

    def names(self, now):
        named, self.named = self.named, []
        return named

    def speaking(self, now):
        return Voice(now, .7, 4., 0.) if self.talking else None

    def hear(self, *_):
        pass

    played = hush = forget = hear


class Visit:
    def __init__(self, session, eyes, ears, mind):
        self.p, self.eyes, self.ears, self.mind = session, eyes, ears, mind

    async def say(self, words, seconds=1.6):
        """Somebody speaks. The words follow a moment later."""
        self.ears.talking, said, line = True, words.split(), f"u{time.monotonic()}"
        for i in range(len(said)):
            await asyncio.sleep(seconds / len(said))
            self.p.policy.offer_direction(12. - self.p.motion.pose.yaw, True)
            self.p.policy.offer_words(line, " ".join(said[:i + 1]), self.p.host.clock())
        self.ears.talking = False

    def did(self, since=0.):
        return [(round(r["t"], 2), r["skill"]) for r in self.mind.log.issued if r["phase"] == "start" and r["t"] + self.mind.began >= since]


def visit(bank, run, *, seed=0):  # noqa: F811
    async def session():
        eyes, ears = Eyes(), Ears()
        mind = LiveMind(Reader(), seed=seed)

        async def film():
            while True:
                eyes.look()
                await asyncio.sleep(1 / 15)

        filming = asyncio.create_task(film())
        try:
            async with play(bank, eyes=eyes, ears=ears, mind=mind) as p:
                await asyncio.sleep(1.5)
                await run(p, Visit(p, eyes, ears, mind))
                assert p.body.total_failures == 0 and p.body.mind is mind and len(p.robot.writers) == 1
        finally:
            filming.cancel()

    return session()


def test_it_answers_bad_news_by_itself_and_tells_system_2_in_words(bank, virtual):  # noqa: F811
    async def run(p, v):
        assert abs(p.motion.pose.yaw - 12) < 4  # it looks at whoever is there
        since = p.host.clock()
        await v.say("My grandmother died this morning.")
        await asyncio.sleep(3.)
        did = [skill for _, skill in v.did(since)]
        assert {"droop", "lean_in", "tilt", "nod", "bow"} & set(did) and not {"bounce", "giggle", "wiggle", "groove"} & set(did), v.did(since)
        told = [e for e in p.events("start") if "doing" in e]
        assert told and "p1" not in str(told)
        assert np.ptp(p.robot.since(since)[:, HEAD], axis=0).max() > 6

    virtual(visit(bank, run))


def test_it_goes_along_less_while_it_speaks_and_keeps_still_as_it_ends(bank, virtual):  # noqa: F811
    async def run(p, v):
        def moved(since):  # degrees a second of the head
            return np.abs(np.diff(p.robot.since(since)[:, [ROLL, YAW]], axis=0)).sum() / (p.host.clock() - since)
        v.eyes.path = lambda t: dict(roll=11 * np.sin(2 * np.pi * t / 2.3))
        await asyncio.sleep(5.)
        since = p.host.clock()
        await asyncio.sleep(4.6)
        along = moved(since)
        p.say(*"I was only looking at the little drum by the harp over there.".split(), gap=.35)
        await asyncio.sleep(1.)
        since = p.host.clock()
        await asyncio.sleep(2.8)
        speaking, since = moved(since), p.host.clock() + .7
        await asyncio.sleep(1.4)
        ends = moved(since)
        await asyncio.sleep(3.)
        since = p.host.clock()
        await asyncio.sleep(4.6)
        assert along > 8 and speaking < .6 * along and ends < .35 * along and moved(since) > .7 * along, (along, speaking, ends, moved(since))

    virtual(visit(bank, run))


@pytest.mark.parametrize("seed", range(3))
def test_after_a_question_it_looks_at_whoever_it_asked_until_they_have_had_time_to_answer(bank, virtual, seed):  # noqa: F811
    """It had turned away and begun to daydream two seconds after "How was your day?", when nobody had spoken to it for a while before that."""
    async def run(p, v):
        await asyncio.sleep(3.)
        since = p.host.clock()
        p.say(*"I am doing well. How was your day?".split(), gap=.3)
        await asyncio.sleep(2.4 + 9.)
        did = {skill for _, skill in v.did(since)}
        assert "daydream" not in did and abs(p.robot.since(since)[:, YAW] - 12).max() < 6, v.did(since)

    virtual(visit(bank, run, seed=seed))


def test_a_bang_startles_it_and_a_stop_silences_everything(bank, virtual):  # noqa: F811
    async def run(p, v):
        since = p.host.clock()
        v.ears.found = [Seen("bang", since - .45)]
        await asyncio.sleep(.6)
        rows = p.robot.since(since)
        assert np.ptp(rows[:30, HEAD], axis=0).max() > 3 and {"startle", "flinch"} & {skill for _, skill in v.did(since)}, v.did(since)
        p.stop()
        stopped = p.host.clock()
        await asyncio.sleep(1.)
        settled = p.host.clock()
        v.eyes.path = lambda t: dict(roll=16 * np.sin(2 * t))
        v.ears.found = [Seen("bang", settled)]
        await v.say("You did that so well, Loopy.")
        await asyncio.sleep(1.5)
        assert not v.did(stopped) and np.ptp(p.robot.since(settled)[:, HEAD], axis=0).max() < .01
        p.ask("Resume.", purpose="release")
        again = p.host.clock()
        await v.say("You did that so well, Loopy.")
        await asyncio.sleep(2.)
        assert v.did(again)

    virtual(visit(bank, run))


def test_a_laugh_that_only_the_namer_knows_is_answered(bank, virtual):  # noqa: F811
    async def run(p, v):
        since = p.host.clock()
        v.ears.named = [Named(since - .9, "laugh", .4, "odd")]
        await asyncio.sleep(1.)
        assert not {"giggle", "perk_up", "check_in"} & {skill for _, skill in v.did(since)}, v.did(since)  # too unlikely
        since = p.host.clock()
        v.ears.named = [Named(since - .9, "laugh", .8, "odd")]
        await asyncio.sleep(1.2)
        assert {"giggle", "perk_up", "check_in"} & {skill for _, skill in v.did(since)}, v.did(since)

    virtual(visit(bank, run))


class Quick:
    """The quick recogniser's side of ``sound.words.QuickWords``."""

    def __init__(self):
        self.fault, self.told = None, []

    def lines(self):
        return self.told

    def status(self):
        return {}


def test_a_sentence_is_one_line_though_two_recognisers_write_it_down(bank, virtual):  # noqa: F811
    async def run(p, v):
        p.body.words = quick = Quick()
        begin = p.host.clock()
        v.ears.talking = True
        await asyncio.sleep(1.)
        v.ears.talking = False
        quick.told = [Line(1, begin - .4, "My grandmother died this", False, begin + .3)]
        await asyncio.sleep(.1)
        quick.told = [Line(1, begin - .4, "My grandmother died this morning.", True, begin + .5)]
        await asyncio.sleep(.6)
        assert "bad_news" in {line["act"] for line in v.mind.meanings.lines.values()}
        p.policy.offer_words("u1", "My grandma died this morning.", p.host.clock())
        await asyncio.sleep(.3)
        assert [x.words for x in v.mind.scene.lines] == ["My grandmother died this morning."]
        quick.fault = "it no longer answers"
        await asyncio.sleep(2.)
        p.policy.offer_words("u1", "My grandma died this morning. I miss her.", p.host.clock())  # the conversation's words again
        assert [x.words.strip() for x in v.mind.scene.lines] == ["My grandmother died this morning.", "I miss her."]

    virtual(visit(bank, run))


def test_a_clap_is_where_the_array_heard_it_and_not_where_somebody_speaks_next(bank, virtual):  # noqa: F811
    async def run(p, v):
        at = p.host.clock()
        yaw = p.motion.pose.yaw
        p.policy.offer_direction(-yaw, False)  # which is old, and what the array goes on saying until it hears something
        p.body.ears.found = [Seen("clap", at)]
        for _ in range(6):
            await asyncio.sleep(.08)  # it takes at least so long
            p.policy.offer_direction(25. - yaw, False)
        for _ in range(2):
            p.policy.offer_direction(-30. - yaw, True)
        (clap,) = v.mind.scene.at(at + .6, AHEAD, MODES).sounds
        assert clap.bearing == pytest.approx(25., abs=3)

    virtual(visit(bank, run))


@pytest.mark.parametrize("batch", [1, 45])
def test_a_rhythm_can_be_copied_however_the_frames_arrive(bank, virtual, batch):  # noqa: F811
    async def run(p, v):
        begin, mirror = p.host.clock(), p.body.stream.mirror
        frames = [Hark(begin + .02 * i, -15. if i % 15 == 5 else -50., 0., 30. if i % 15 == 5 else 0.) for i in range(45)]
        for i in range(0, 45, batch):
            v.ears.harks = lambda part=frames[i:i + batch]: part
            v.ears.taps = tuple(begin + x for x in (.1, .4, .7) if .02 * (i + batch) > x)
            p.body._hear(begin + .02 * (i + batch - 1) + .4)
        assert np.diff(mirror.voice.taps) == pytest.approx([.3, .3], abs=.03)
        assert mirror.rhythm(begin + 1.3) is not None

    virtual(visit(bank, run))


def test_its_ears_shiver_in_the_freeze_that_ends_a_dance_of_its_own(bank, virtual, monkeypatch):  # noqa: F811
    monkeypatch.setattr("loopy.motion.stream_body.SHIVER_ODDS", 1.)
    monkeypatch.setattr("loopy.motion.stream_body.SHIVER_S", (.4, .5))
    shivers = []

    async def run(p, v):
        shiver = p.body.stream.shiver
        p.body.stream.shiver = lambda now: shiver(now) and (shivers.append(now) or True)
        clock = p.host.clock
        v.ears.found = [Seen("music_start", clock() - .1)]
        v.ears.beat = lambda now: Beat(.5 * math.ceil(now / .5), .5)
        await asyncio.sleep(6.)
        assert p.doing in DANCES and not shivers
        v.ears.beat, v.ears.found = lambda now: None, [Seen("music_stop", clock() - .1)]
        await asyncio.sleep(1.6)
        assert len(shivers) == 1 and p.doing == "freeze"

    virtual(visit(bank, run))


def test_music_ends_with_the_ears_that_heard_it(bank, virtual):  # noqa: F811
    """Once for everybody who waits for its end, and it may begin again when there are ears again."""
    async def run(p, v):
        ears, now = RoomEars(), p.host.clock()

        def line(at, *seen):
            return dict(at=at, room=[-20., 0., 0.], beat=None, voice=None, taps=[], new=[], seen=seen)

        p.body.ears = ears
        ears._take(line(now, ("music_start", now)))
        p.body._hear(now)
        assert p.body.music and v.mind.scene.at(now, AHEAD, MODES).music[0].going
        ears._lose()  # its process has gone, and no beat had been found yet
        assert [e.kind for e in ears.seen] == ["music_stop"]
        p.body._hear(now + .1)
        assert not p.body.music and not v.mind.scene.at(now + .1, AHEAD, MODES).music[0].going
        ears._lose()
        assert not ears.seen
        ears._take(line(now + 3, ("music_start", now + 3)))
        p.body._hear(now + 3)
        assert v.mind.scene.at(now + 3, AHEAD, MODES).music[0].going
        p.body.ears = None  # and if nothing is ever heard again
        for i in range(400):
            v.mind.scene.pulse(now + 3 + .02 * i, None)
        assert not v.mind.scene.at(now + 11, AHEAD, MODES).music[0].going

    virtual(visit(bank, run))


def test_a_request_has_the_body_and_judgment_takes_over_afterwards(bank, virtual):  # noqa: F811
    async def run(p, v):
        assert p.perform(dict(skill="tilt", hold_s=2))["status"] == "accepted"
        since = p.host.clock()
        await v.say("My grandmother died this morning.")
        assert p.body.run is not None and not v.did(since)
        await p.until(lambda: p.body.run is None)
        await asyncio.sleep(3.)
        since = p.host.clock()
        await v.say("You did that so well, Loopy.")
        await asyncio.sleep(2.)
        assert v.did(since)

    virtual(visit(bank, run))


def test_the_head_goes_with_the_persons_head(bank, virtual):  # noqa: F811
    async def run(p, v):
        begin = p.host.clock()

        def path(t):  # a slow tilt to each side
            return dict(roll=18 * np.sin(2 * np.pi * (t - begin) / 7))
        v.eyes.path = path
        await asyncio.sleep(21.)
        t = np.array([x for x in p.robot.times if x >= begin + 3])
        us, them = p.robot.since(begin + 3)[:, ROLL], np.array([path(x)["roll"] for x in t])
        best = max(np.corrcoef(them[:-k], us[k:])[0, 1] for k in range(10, 60, 5))
        assert best > .6 and np.ptp(us) > 12, (best, np.ptp(us), v.did())

    virtual(visit(bank, run))


def test_system_2_hears_once_that_it_goes_along_and_when_that_is_over(bank, virtual):  # noqa: F811
    async def run(p, v):
        begin = p.host.clock()
        v.eyes.path = lambda t: dict(roll=18 * np.sin(2 * np.pi * (t - begin) / 3.5) * (t < begin + 16))
        await asyncio.sleep(16.)
        told = [e for e in p.events("start") if e.get("note") == KEEPS]
        assert len(told) == 1 and told[0]["doing"] == "copy_head" and told[0]["at"] < begin + 12 and "p1" not in str(told), p.events()
        assert not [e for e in p.events("end") if e["id"] == told[0]["id"] and e["at"] < begin + 12]
        await asyncio.sleep(12.)
        ended = [e for e in p.events() if e["id"] == told[0]["id"] and e["phase"] != "start"]
        assert len(ended) == 1 and ended[0]["phase"] == "end" and not p.body.along.keeps, p.events()

    virtual(visit(bank, run))


def test_a_hand_before_the_face_does_not_end_the_company(bank, virtual):  # noqa: F811
    async def run(p, v):
        begin, partners = p.host.clock(), []

        def path(t):  # the same tilts, and for a third of every second and a half nothing to read
            return dict(roll=None, facing=False) if (t - begin) % 1.5 > 1. else dict(roll=18 * np.sin(2 * np.pi * (t - begin) / 7))
        v.eyes.path = path
        for _ in range(200):
            await asyncio.sleep(.1)
            partners.append(v.mind.company.who)
        t = np.array([x for x in p.robot.times if x >= begin + 3])
        us, them = p.robot.since(begin + 3)[:, ROLL], 18 * np.sin(2 * np.pi * (t - begin) / 7)
        best = max(np.corrcoef(them[:-k], us[k:])[0, 1] for k in range(10, 60, 5))
        assert set(partners) == {"p1"} and best > .6 and np.ptp(us) > 12, (partners.count("p1"), best, np.ptp(us))

    virtual(visit(bank, run))


def test_a_wave_is_answered_once_though_it_goes_on(bank, virtual):  # noqa: F811
    async def run(p, v):
        now = p.host.clock()
        for k in range(12):
            v.eyes.told = [Event(now - .8, now + .1 * k, now, "p1", "wave", 2 + k // 3, 1., .9)]
            await asyncio.sleep(.1)
        await asyncio.sleep(2.5)
        answers = [skill for _, skill in v.did(now) if skill in ("greet", "perk_up", "ear_perk", "caught")]
        assert len(answers) == 1, v.did(now)

    virtual(visit(bank, run))


def test_without_eyes_it_attends_as_before_and_with_them_it_judges_again(bank, virtual):  # noqa: F811
    async def run(p, v):
        p.face = -20., -9.
        v.eyes.fault = "TimeoutError"
        await asyncio.sleep(2.5)
        assert p.body.thought is None and p.doing == "look" and abs(p.motion.pose.yaw + 20) < 3
        v.eyes.fault = None
        await asyncio.sleep(3.)
        assert p.body.thought is not None and abs(p.motion.pose.yaw - 12) < 6, p.motion.pose.yaw

    virtual(visit(bank, run))


@pytest.mark.parametrize("where", ["step", "scene"])
def test_a_judgment_that_fails_leaves_a_body_that_attends(bank, virtual, where):  # noqa: F811
    async def session():
        eyes, mind = Eyes(), LiveMind()

        def broken(*_, **__):
            raise KeyError("rules")

        async with play(bank, eyes=eyes, ears=Ears(), mind=mind) as p:
            await asyncio.sleep(1.)
            if where == "step":
                mind.step = broken
            else:
                mind.scene.pulse = broken
            for _ in range(45):
                eyes.look()
                await asyncio.sleep(1 / 15)
            assert p.body.mind is None and p.body.total_failures == 0 and p.doing == "look" and abs(p.motion.pose.yaw - 12) < 3
            assert p.perform(dict(skill="nod"))["status"] == "accepted"

    virtual(session())


def test_left_alone_it_has_a_life_of_its_own_that_nobody_is_told_of_and_the_first_word_ends(bank, virtual):  # noqa: F811
    async def run(p, v):
        v.mind.room = SimpleNamespace(curios=SimpleNamespace(spots=tuple(Spot(f"spot{b}", b, -6., .7, "orange", 0.) for b in (-30., 32.)), light=.6, window=None, status=dict))
        v.eyes.here, since = False, p.host.clock()
        await asyncio.sleep(TALKED_S + 45.)
        mine = [r for r in v.mind.log.issued if r["phase"] == "start" and r["note"] == BY_ITSELF]
        assert 1 <= len(mine) <= 5 and mine[0]["t"] > TALKED_S
        rows = p.robot.since(since + TALKED_S)[:, HEAD]
        assert np.ptp(rows, axis=0).max() > 15 and (abs(np.diff(rows, axis=0)).max(1) < .04).mean() > .6  # it moves, and mostly it does not
        assert not [e for e in p.events() if e.get("note") == BY_ITSELF] and v.mind.doings(p.host.clock())
        while v.mind.pastime.busy_until < p.host.clock() - v.mind.began + 2:  # until it is up to something again
            await asyncio.sleep(.1)
        spoken = p.host.clock()
        await v.say("So what do you see over there?")
        after = [r for r in v.mind.log.issued if r["t"] + v.mind.began > spoken and r["phase"] in ("start", "revise")]
        assert after and after[0]["t"] + v.mind.began < spoken + 1. and not any(r["note"] == BY_ITSELF for r in after)
        await asyncio.sleep(TALKED_S - 1.)
        assert not [r for r in v.mind.log.issued if r["t"] + v.mind.began > spoken and r["note"] == BY_ITSELF and r["phase"] == "start"]

    virtual(visit(bank, run))


def test_a_camera_that_stands_still_for_two_seconds_begins_nothing(bank, virtual):  # noqa: F811
    """On the robot's day it did so five times a minute, and each time Loopy forgot who was there, looked ahead and looked at them again."""
    async def run(p, v):
        await asyncio.sleep(3.)
        look, begin, begun, react = v.eyes.look, p.host.clock(), [], p.body.stream.react

        def noted(now, reaction, **more):
            begun.append((round(now - begin, 1), reaction.phase, reaction.skill, reaction.about))
            return react(now, reaction, **more)
        p.stalls = lambda: (p.host.clock() - begin) % 6 < 1.9
        p.body.stream.react, v.eyes.look = noted, lambda: None if p.stalls() else look()
        for _ in range(240):
            await asyncio.sleep(.1)
            assert p.body.thought is not None  # it goes on judging by what it knows
        assert not [r for r in begun if r[2] == "look" and not r[3]], begun

    virtual(visit(bank, run))


def test_what_only_passes_for_speech_does_not_move_the_ears(bank, virtual):  # noqa: F811
    async def run(p, v):
        voice, plain = p.body.stream.mirror.voice, v.ears.harks
        energy = []

        async def listen(seconds):
            energy.clear()
            for _ in range(round(seconds * 10)):
                await asyncio.sleep(.1)
                energy.append(voice.energy)
            return max(energy)
        # The robot's own motors: likely speech by the net, without a pitch, so ``speaking`` says that nobody does.
        v.ears.harks = lambda: [Hark(time.monotonic() - .39, -20., .9, 0.)]
        assert await listen(4.) < .05
        v.ears.harks, v.ears.talking = plain, True
        assert await listen(2.) > .5

    virtual(visit(bank, run))


@pytest.mark.parametrize("off", [-3.5, 0., 2.])
def test_it_looks_somebody_in_the_face_however_far_the_head_stands_from_where_it_was_told_to_be(bank, virtual, off):  # noqa: F811
    async def run(p, v):
        p.policy.read_pose = lambda: replace(p.motion.pose, pitch=p.motion.pose.pitch + off)
        await asyncio.sleep(9.)
        high = [p.motion.pose.pitch + off for _ in range(3) if not await asyncio.sleep(1.)]
        assert np.median(high) == pytest.approx(-8., abs=1.3), (high, p.body.stream.sag)  # their face is 8 degrees up, by the pictures

    virtual(visit(bank, run))


def test_a_raised_chin_does_not_stay_before_somebody(bank, virtual):  # noqa: F811
    async def run(p, v):
        now = p.host.clock()
        p.body.stream.react(now, Reaction("start", "perk_up", "p1", 12., "calm", .7))
        await asyncio.sleep(4.)
        pitch = p.robot.since(now)[:, 1]
        assert pitch.min() < -11 and pitch[-1] == pytest.approx(-8., abs=1.3)  # up it goes, as the gesture has it, and down again

    virtual(visit(bank, run))
