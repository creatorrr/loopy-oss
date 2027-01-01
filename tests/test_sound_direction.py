"""Noises and voices from the side: what the robot's microphone array says of them, and whether Loopy looks there.

The array's answers are those it gave on 11 October and 25 December 2026: the last angle again and again until it hears something,
"straight ahead" four times in ten for what is to one side, and now and then 57 degrees left for nothing at all.
"""

import asyncio
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.contracts.performance import Seen
from loopy.contracts.sound_direction import Fresh
from loopy.judgment.facts import Heard, Perceived, Sight, Voice
from loopy.judgment.live import LiveScene
from loopy.judgment.log import Log
from loopy.judgment.rules import Context, Cue, Then, react
from loopy.judgment.watch import Reader
from loopy.sound.room import Hark, Named
from tests.test_live_scene import AHEAD, MODES, person, talk, watch
from tests.test_live_visits import Crowd, visit
from tests.test_stream_body import BODY, YAW, bank, virtual  # noqa: F401


def test_what_the_array_says_again_is_not_news():
    fresh = Fresh()
    said = [(4., False), (4., False), (-41., True), (-41., True), (-41., False), (-3., False), (-3., False), (None, False), (-3., False)]
    assert [fresh(*x) for x in said] == [False, False, True, True, False, True, False, False, False]


# The scene


@pytest.fixture
def scene():
    scene = LiveScene()
    scene.wake(100.)
    return scene


def quiet(scene, begin, end, loud=(), level=-15.):
    for at in np.arange(begin, end, .02):
        scene.room([Hark(at, level if any(t <= at < t + .15 for t in loud) else -55., 0., 0.)], False)


def about(deg):
    return pytest.approx(deg, abs=8.)  # the array makes angles a little too small


def heard(scene, now):
    return [(h.what, h.bearing) for h in scene.at(now, AHEAD, MODES).sounds]


def test_an_answer_about_the_last_voice_is_no_answer_about_a_bang(scene):
    seen = watch(scene, 100.5, 3., lambda at: person(at, bearing=0.))
    talk(scene, seen - 1.5, 1., 1.)  # their voice, straight ahead
    scene.hear(Seen("bang", seen + .5))
    assert heard(scene, seen + .9) == [("a sudden loud noise", None)]
    scene.toward(seen + .5, -2., True)
    assert heard(scene, seen + .92) == [("a sudden loud noise", None)]  # it says so of much that is to one side
    scene.toward(seen + .65, -44., True)
    assert heard(scene, seen + .94) == [("a sudden loud noise", about(-44.))] == heard(scene, seen + 3)


def test_a_bang_while_somebody_talks_is_not_where_they_are(scene):
    seen = watch(scene, 100.5, 3., lambda at: person(at, bearing=2.))
    now = talk(scene, seen - 1., 1.5, 2.)
    scene.hear(Seen("bang", now - .4))
    assert heard(scene, now + .3) == [("a sudden loud noise", None)]
    scene.toward(now - .2, 45., True)
    assert heard(scene, now + .3) == [("a sudden loud noise", about(45.))]


@pytest.mark.parametrize("off,level,told", [(-45., -15., [("a sound", about(-45.))]), (3., -15., [("a sound", None)]), (-45., -45., []), (None, -15., [("a sound", None)])])
def test_a_whistle_that_nobody_can_name_is_worth_an_ear_when_it_is_loud_and_a_look_when_it_is_to_one_side(scene, off, level, told):
    watch(scene, 100.5, 3., person)
    quiet(scene, 101., 104., [103.], level)
    scene.begin(103.)
    if off is not None:
        scene.toward(103.1, off, True)
    assert heard(scene, 103.7) == told


def test_what_goes_on_and_on_is_less_and_less_of_a_surprise(scene):
    for i, at in enumerate((103., 106., 109.)):
        quiet(scene, at - 2., at + .6, [at])
        scene.begin(at)
        scene.toward(at + .1, 45., True)
        assert scene.at(at + .6, AHEAD, MODES).sounds[-1].like_before == i
        scene.name(at, "background", .9)  # harmless, so it gets no name, but it counts


def test_a_bang_is_known_for_one_although_it_had_no_name_at_first(scene):
    quiet(scene, 101., 103.1, [103.])
    scene.begin(103.)
    scene.toward(103.05, 45., True)
    assert not heard(scene, 103.45)  # it may be told for a bang at any moment, and is no reason yet to turn round
    quiet(scene, 103.1, 104.)
    assert heard(scene, 103.5) == [("a sound", about(45.))]
    scene.hear(Seen("bang", 103.02))
    assert heard(scene, 103.7) == [("a sudden loud noise", about(45.))]
    scene.begin(103.1)
    assert len(scene.noises) == 1


def test_the_array_is_sooner_than_the_ears_and_nothing_it_said_of_a_voice_is_lost(scene):
    for at in (103., 103.1, 103.2):
        scene.toward(at, 45., True)
    talk(scene, 103.05, .3)
    (voice,) = scene.at(103.4, AHEAD, MODES).voices
    assert voice.bearing == about(45.)


# What Loopy does about it


def test_somebody_unseen_who_only_chats_gets_a_look_and_the_third_time_none():
    reader = Reader(SimpleNamespace(persona="at_home", modes=MODES, speech=(), events=(), seed=0), None, lambda *a: ("chat", .3, .9))
    p = Perceived(5., "at_home", MODES, AHEAD, [], [], [Voice("voice 2", "and then", 1.5, 0., -50., "", "", False, -52.)], [], [], None, False, 1.)
    context, answer = reader(p, Log())
    assert max(context.cues, key=lambda c: c.strength).kind == "voice_offscreen"
    assert all(r.bearing == -52 for r in answer.reactions if r.phase == "start") and any(r.skill == "look" for r in answer.reactions)
    again = react(Context((Cue("voice_offscreen", .2, "speaker", -50., 1., .8, repeats=2),)))
    assert {r.skill for r in again.reactions} == {"still", "ear_flick"}


@pytest.mark.parametrize("sees, bearing, unseen", [(dict(mouth=1.4), -164., False), (dict(mouth=1.4), -36., False), (dict(contact=3.), -36., False),
                                                   (dict(mouth=.3, contact=3.), -36., True), (dict(mouth=.7), -36., True), ({}, -36., True)])
def test_somebody_who_is_seen_to_talk_is_not_looked_for_elsewhere(sees, bearing, unseen):
    """The array can put a voice behind her although whoever talks sits before her. She is not to turn to nobody for that."""
    reader, log, moves = Reader(SimpleNamespace(persona="at_home", modes=MODES, speech=(), events=(), seed=0), None, lambda *a: ("", 0., 0.)), Log(), dict(facing=1., **sees)
    kinds = set()
    for t in np.arange(1., 4., .08):
        them = Sight("p1", "person", "person", -9., 20., .7, "middle", t, .45, .9, "medium", moves=moves)
        voice = Voice("voice 1", "", round(t - 1., 2), 0., bearing if t > 2.2 else -9., "", "", False, bearing if t > 2.2 else None)
        context, _ = reader(Perceived(round(float(t), 2), "at_home", MODES, (-8., -20.), [them], [], [voice], [], [], None, False, 0.), log)
        kinds |= {c.kind for c in context.cues}
    assert ("voice_offscreen" in kinds) == unseen


@pytest.mark.parametrize("sees, unseen", [(dict(mouth=.2, contact=3.), True), (dict(mouth=1.4, contact=3.), False), (dict(contact=3.), False)])
def test_a_call_from_somebody_out_of_view_is_not_taken_for_whoever_listens(sees, unseen):
    """Whoever looks into her eyes with still lips only listens. Then a call from the side is somebody else's, and she turns to it."""
    reader, log, kinds = Reader(SimpleNamespace(persona="at_home", modes=MODES, speech=(), events=(), seed=0), None, lambda *a: ("", 0., 0.)), Log(), set()
    for t in np.arange(1., 4., .08):
        them, ago = Sight("p1", "person", "person", -9., 20., .7, "middle", t, .45, .9, "medium", moves=dict(facing=1., **sees)), t - 2.
        voices = [Voice("voice 1", "", round(ago, 2), 0., -70., "", "", False, -70. if ago > .4 else None)] if ago > .1 else []
        context, _ = reader(Perceived(round(float(t), 2), "at_home", MODES, (-8., -20.), [them], [], voices, [], [], None, False, 0.), log)
        kinds |= {c.kind for c in context.cues}
    assert ("voice_offscreen" in kinds) == unseen


def test_eyes_alone_prove_nothing_when_somebody_else_has_been_about():
    """Lips are not read in every tenth picture, and whoever has just gone out of view may be the one who calls."""
    reader, log, who = Reader(SimpleNamespace(persona="at_home", modes=MODES, speech=(), events=(), seed=0), None, lambda *a: ("", 0., 0.)), Log(), set()
    for t in np.arange(1., 14., .08):
        here = [Sight(name, "person", "person", bearing, 20., .7, "middle", t, .45, .9, "medium", moves=dict(facing=1., contact=3.)) for name, bearing in (("p1", -9.), ("p2", 40.)) if name == "p1" or t < 5]
        voices = [Voice("voice 1", "Loopy, over here", round(t - 12., 2), 0., -70., "", "", False, -70. if t > 12.4 else None)] if t > 12.1 else []
        context, _ = reader(Perceived(round(float(t), 2), "at_home", MODES, (-8., -20.), here, [], voices, [], [], None, False, 0.), log)
        who |= {c.about for c in context.cues if t > 12.1 and c.kind == "speech"}
    assert "speaker" in who  # and not p1, who only listened


@pytest.mark.parametrize("voice, others", [("1-theirs", 0), ("1-another's", 0), ("", 1)])
def test_lips_that_move_are_no_proof_against_a_known_voice_or_when_two_do(voice, others):
    """Somebody may eat or laugh while another person speaks out of view."""
    reader, log, kinds = Reader(SimpleNamespace(persona="at_home", modes=MODES, speech=(), events=(), seed=0), None, lambda *a: ("", 0., 0.)), Log(), set()
    reader.watcher.whose.begin("1-")
    for name, whose in (("1-theirs", "p1"), ("1-another's", "p9")):
        reader.watcher.whose.learn(-1., name, whose, 5.)
    for t in np.arange(1., 4., .08):
        here = [Sight(f"p{k + 1}", "person", "person", -9. + 30 * k, 20., .7, "middle", t, .45, .9, "medium", moves=dict(facing=1., mouth=1.4)) for k in range(1 + others)]
        said = Voice("voice 1", "", round(t - 1., 2), 0., -70. if t > 2.2 else -9., "", "", False, -70. if t > 2.2 else None, voice=voice)
        context, _ = reader(Perceived(round(float(t), 2), "at_home", MODES, (-8., -20.), here, [], [said], [], [], None, False, 0.), log)
        kinds |= {c.kind for c in context.cues}
    assert ("voice_offscreen" in kinds) == (voice != "1-theirs")


def test_after_a_fright_from_nobody_knows_where_it_listens_or_looks_round():
    for bearing, skills in ((None, {"tilt", "scan"}), (-40., {"inspect", "peek", "look"})):
        x = Context((Cue("bang", 1., "sound", bearing, .8, .8),), then=Then("curious", .9), company=("p1", 4.))
        assert {r.skill for r in react(x).reactions} == skills
        later = replace(x, cues=(replace(x.cues[0], age=2.5),))
        assert {r.skill for r in react(later).reactions} == skills
        assert {(r.skill, r.about) for r in react(replace(later, answers=True, astray=True)).reactions} == {("look", "p1")}  # unless somebody waits for her answer


def test_a_strange_noise_from_nobody_knows_where_gets_a_listening_pose_once_and_not_before_the_array_has_had_its_time():
    def cues(ago, before=0, loud="loud"):
        watcher = Reader(SimpleNamespace(persona="at_home", modes=MODES, speech=(), events=(), seed=0), None, lambda *a: ("", 0., 0.))
        context, _ = watcher(Perceived(5., "at_home", MODES, AHEAD, [], [Heard(ago, "a sound", .5, "", None, loud, False, before)], [], [], [], None, False, ago), Log())
        return [c.kind for c in context.cues], {r.skill for r in react(context).reactions if r.phase == "start"}
    assert cues(.4)[0] == cues(.7, before=1)[0] == cues(.7, loud="ordinary")[0] == [] and cues(.7) == (["odd_sound"], {"ear_perk", "tilt"})


def test_a_clap_from_elsewhere_is_answered_there_and_one_from_their_side_to_them():
    who = ("p1", 4.)
    for bearing, about in ((-50., "sound"), (12., "p1")):
        answer = react(Context((Cue("clap", .2, "sound", bearing, .8, .8),), company=who))
        assert {r.about for r in answer.reactions if r.phase == "start"} == {about}


class Room:
    """A visitor straight ahead, an array that is asked ten times a second, and ears that know of a noise after 0.45 s."""

    def __init__(self, p, v):
        self.p, self.v, self.angle, self.due, self.levels, self.asked = p, v, 1., [], [], asyncio.create_task(self._ask())
        self.at = time.monotonic() - .4
        v.ears.harks, v.ears.begun, self.new = self._harks, self._begun, []

    async def _ask(self):
        while True:
            now = time.monotonic()
            ready, self.due = [a for a in self.due if a[0] <= now], [a for a in self.due if a[0] > now]
            for _, room in ready:
                self.angle = room if abs(room) < 12 else room - self.p.motion.pose.yaw
            self.p.policy.offer_direction(self.angle, bool(ready))
            await asyncio.sleep(.1)

    def _harks(self):
        begin, self.at = self.at, time.monotonic() - .4
        return [Hark(t, -14. if any(a <= t < a + .15 for a in self.levels) else -55., 0., 0.) for t in np.arange(begin, self.at, .02)]

    def _begun(self):
        ready, self.new = [t for t in self.new if t < time.monotonic() - .42], [t for t in self.new if t >= time.monotonic() - .42]
        return ready

    def noise(self, *said):
        """It sounds now, and the array answers with these: (seconds from now, bearing in the room, or 0 for its usual mistake)."""
        now = time.monotonic()
        self.due += [(now + after, room) for after, room in said]
        self.levels.append(now)
        self.new.append(now)
        return now


def test_it_looks_at_a_clap_from_the_side_with_head_and_body_and_comes_back(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=0.)) as (p, v):
            room = Room(p, v)
            await asyncio.sleep(3.)
            at = room.noise((.12, 0.), (.25, -62.))  # no bang to the ears, and never named
            await asyncio.sleep(2.4)
            rows = p.robot.since(at)
            assert rows[:, YAW].min() < -38 and rows[:, BODY].min() < -15, v.did(at)
            times = np.array([t for t in p.robot.times if t >= at]) - at
            assert .4 < times[np.argmax(rows[:, YAW] < -8)] < 1.2  # it waits for the answer, and no longer
            await asyncio.sleep(4.)
            there = np.sum(p.robot.since(at)[:, YAW] < -35) / len(p.robot.since(at)) * (time.monotonic() - at)
            assert there > 1.3 and abs(p.motion.pose.yaw) < 5  # long enough to see what it was
            room.asked.cancel()

    virtual(run())


def test_after_a_bang_it_starts_and_soon_looks_there(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=0.), seed=1) as (p, v):
            room = Room(p, v)
            await asyncio.sleep(3.)
            at = room.noise((.15, -48.), (.3, 0.))
            await asyncio.sleep(.46)
            v.ears.found = [Seen("bang", at)]
            await asyncio.sleep(1.3)
            assert {"startle", "flinch"} & {skill for _, skill in v.did(at)} and p.motion.pose.yaw < -10, v.did(at)
            await asyncio.sleep(.7)
            assert p.motion.pose.yaw < -30
            room.asked.cancel()

    virtual(run())


@pytest.mark.parametrize("what", ["an old answer", "a small noise", "its own ears"])
def test_it_turns_for_none_of_these(bank, virtual, what):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=0.)) as (p, v):
            room = Room(p, v)
            if what == "an old answer":
                room.angle = -50.  # from long ago, and of this bang the array has nothing to say
            await asyncio.sleep(1.5)
            if what == "its own ears":
                p.body.whirred.append(time.monotonic() - .1)
            at = room.noise(*[] if what == "an old answer" else [(.15, -45.)])
            if what == "a small noise":
                room.levels.clear()
                v.ears.named = [Named(at, "background", .8, "odd")]
            await asyncio.sleep(.46)
            v.ears.found = [Seen("bang", at)] if what == "an old answer" else []
            await asyncio.sleep(1.8)
            did = {skill for _, skill in v.did(at)}
            assert not did & {"look", "inspect", "peek"} and ("scan" in did or abs(p.robot.since(at)[:, YAW]).max() < 8), v.did(at)
            room.asked.cancel()

    virtual(run())


def test_its_own_voice_is_nothing_new_once_it_is_over(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=0.)) as (p, v):
            p.policy.offer_direction(0., False)
            p.say("Well", "well", at=.05, gap=.4)
            await asyncio.sleep(.3)
            p.policy.offer_direction(33., True)
            await asyncio.sleep(1.6)
            p.policy.offer_direction(33., False)
            assert not v.mind.scene.headings and p.body.sound is None
            p.policy.offer_direction(-20., False)
            assert len(v.mind.scene.headings) == 1

    virtual(run())


def test_an_answer_counts_from_where_the_head_was_when_it_sounded(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=0.)) as (p, v):
            p.ask(movement="look_left", endpoint="hold")
            await p.until(lambda: p.motion.pose.yaw > 15)
            then = dict(p.motion.written)
            late = min(then, key=lambda t: abs(t - (time.monotonic() - .39)))
            assert p.motion.pose.yaw - then[late][YAW] > 5
            p.policy.offer_direction(30., True)
            assert p.body.sound[1] == pytest.approx(then[late][YAW] + 30, abs=1.5)

    virtual(run())
