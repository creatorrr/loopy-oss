"""Where in the room a sound is: many answers of a line of microphones that turns with the head, and what Loopy does while they do not say."""

import asyncio
import time
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.contracts.performance import Seen
from loopy.judgment import whence
from loopy.judgment.facts import Heard, Perceived, Voice
from loopy.judgment.live import LiveScene
from loopy.judgment.log import Log
from loopy.judgment.rules import WONDER_S, Context, Cue, Doing, react
from loopy.judgment.watch import Reader
from loopy.sound.room import Hark
from tests.test_live_scene import AHEAD, MODES, person, talk, watch
from tests.test_live_visits import Crowd, visit
from tests.test_stream_body import BODY, ROLL, YAW, bank, virtual  # noqa: F401

LOUD = -18.


def says(room, yaw=0., roll=0., pitch=-8.):
    """What a perfect array says of a sound at ``room``. It makes angles a tenth too small, as the robot's does."""
    return whence.SIZE * float(whence.heard_at(room, yaw, pitch, roll))


def heard(room, yaws, every=.3, fault=None):
    """An answer for each of these positions of the head."""
    return [whence.Answer(i * every, says(room, yaw) if fault is None else fault, yaw, -8., level=LOUD) for i, yaw in enumerate(yaws)]


def found(answers, **more):
    return whence.place(whence.chances(answers, answers[-1].at if answers else 0., **more))


def there(place, room, within=8.):
    return whence.apart(place.bearing, room) < within


@pytest.mark.parametrize("room", [0., 35., -60.])
def test_front_and_behind_are_one_angle_until_the_head_turns(room):
    behind = 180. - room if room else 180.
    assert says(room) == pytest.approx(says(behind), abs=2.5)  # not quite the same, because the head looks up a little
    still, back = found(heard(room, [0.] * 6)), found(heard(behind, [0.] * 6))
    assert still.sides and back.sides and there(still, room) and there(back, room)  # it takes what is in front for likelier, and is not sure
    for true in (room, behind):
        turned = found(heard(true, [0., 0., 10., 20., 20., 10.]))
        assert there(turned, true) and turned.sure > .8 and not turned.sides


def test_ten_degrees_go_one_way_in_front_and_the_other_way_behind():
    assert says(20., 10.) - says(20.) == pytest.approx(-9, abs=1) and says(160., 10.) - says(160.) == pytest.approx(9, abs=1)


@pytest.mark.parametrize("fault", [27., 58., -25., 0.])
def test_what_the_array_says_for_no_reason_is_no_place_however_often_and_wherever_the_head_is(fault):
    place = found(heard(0., [0., 12., -12., 8., -15., 3.], fault=fault))
    assert place.sure < .5
    faint = [whence.Answer(a.at, a.off, 0., level=-45.) for a in heard(0., [0.] * 3, fault=27.)]
    assert found(faint).sure < .4  # and what is faint says it more often


def test_somebody_far_to_the_right_is_heard_there_and_not_taken_for_a_false_angle():
    """A voice from far to the right comes out as -57 or so, and half of the time as "straight ahead". No false angle is ever that far to the right."""
    found = whence.place(whence.chances([whence.Answer(.1 * k, off, 5.) for k, off in enumerate((-57., 0., -55., 0.))], .4))
    assert found.bearing == pytest.approx(-59., abs=8.) and found.sure > .5


def test_faults_between_do_not_hide_the_place():
    answers = heard(-50., [0., 5., 10., 0., -5., 8.])
    for i, fault in ((1, 0.), (2, 27.), (4, 58.)):
        answers[i].off = fault
    assert there(found(answers), -50.) and found(answers).sure > .6


def test_what_is_said_again_ten_times_a_second_counts_for_less():
    once, often = heard(40., [0.]), heard(40., [0.] * 5, every=.1)
    for a in often[1:]:
        a.counts = whence.AGAIN
    new = heard(40., [0.] * 5)
    assert found(once).sure < found(often).sure <= found(new).sure


def test_a_face_settles_it_and_nobody_where_somebody_would_be_seen_opens_it_again():
    ahead = heard(5., [0.] * 4)
    with_face = found(ahead, seen=whence.by_eye(0., 28., [(4., True)]))
    alone = found(ahead, seen=whence.by_eye(0., 28., []))
    blind = found(ahead, seen=whence.by_eye(0., 28., [], looking=False))
    assert there(with_face, 5.) and with_face.sure > .9 and not with_face.sides
    assert there(alone, 5.) and there(blind, 5.) and alone.sides and blind.sides and blind.doubt < alone.doubt


def test_with_the_measured_faults_a_turn_of_twenty_degrees_tells_front_from_behind_and_a_still_head_does_not():
    rng = np.random.default_rng(3)
    right = {}
    for turn in (0., 20.):
        for behind in (False, True):
            n = 0
            for _ in range(60):
                room = float(rng.uniform(-70, 70))
                room = (360. - room) % 360. - 180. if behind else room
                yaws = [0.] * 5 + [turn] * 6
                answers = heard(room, yaws)
                for a in answers:
                    u = rng.random()
                    a.off = a.off + rng.normal(0, 5) if u < .52 else rng.normal(0, 1.5) if u < .8 else float(rng.choice([27, 58])) if u < .93 else rng.uniform(-88, 88)
                n += (abs(found(answers).bearing) > 90) == behind
            right[turn, behind] = n / 60
    assert right[0., True] < .1 and right[20., True] > .6 and right[20., False] > .85


# The scene


@pytest.fixture
def scene():
    scene = LiveScene()
    scene.wake(100.)
    return scene


def knock(scene, at, off=None):
    for t in np.arange(at - 1., at + .9, .02):
        scene.room([Hark(t, -10. if at <= t < at + .1 else -55., 0., 0.)], False)
    scene.hear(Seen("bang", at))
    if off is not None:
        scene.toward(at + .02, off, True, off)
    return scene.at(at + .8, AHEAD, MODES).sounds[-1]


def test_a_second_clap_adds_to_the_first(scene):
    assert knock(scene, 103., 27.).bearing is None  # which it says for no reason as well
    scene.wake(103.5)
    assert knock(scene, 105., -40.).bearing == pytest.approx(-45, abs=8)
    assert knock(scene, 108., 27.).bearing == pytest.approx(-45, abs=8)
    assert knock(scene, 111., -42.).bearing == pytest.approx(-45, abs=8)
    assert knock(scene, 114.).bearing == pytest.approx(-45, abs=8)  # and one without an answer is taken to be there too
    assert knock(scene, 130.).bearing is None  # but not after a while


def test_a_voice_is_told_with_both_places_and_with_one_when_the_head_has_turned(scene):
    for i, at in enumerate(np.arange(101., 104.5, .3)):
        yaw = 0. if at < 102.4 else 20.
        off = says(160., yaw)
        scene.see(at, [])
        talk(scene, at, .3)
        scene.toward(at + .05, yaw + off, True, off, (-8., 0.))
        (voice,) = scene.at(at + .29, (yaw, -8.), MODES).voices
        if 1 < i < 4:
            assert voice.bearing == pytest.approx(20, abs=8) and voice.other == pytest.approx(160, abs=8)
    assert voice.bearing == voice.again == pytest.approx(160, abs=8) and voice.other is None
    assert scene.where(at + .3, "voice") == scene.where(at + .3, "sound") == voice.bearing


def test_somebody_in_view_who_speaks_is_where_they_are_seen_whatever_is_said_for_no_reason(scene):
    seen = watch(scene, 100.5, 3., lambda at: person(at, bearing=4.))
    for at in np.arange(seen - 1.5, seen, .1):
        talk(scene, at, .1)
        scene.toward(at, 27. if round(at * 10) % 3 else 3., True)
    (voice,) = scene.at(seen, AHEAD, MODES).voices
    assert voice.near == "p1" and voice.bearing == pytest.approx(4, abs=8)


def test_one_wild_answer_sends_nobody_looking_elsewhere(scene):
    """While somebody in view talks the array says something else three times, and never the same. Nor is one answer after Loopy's own words a voice."""
    seen = watch(scene, 100.5, 3., lambda at: person(at, bearing=2.))
    said = {2: -44., 5: 65., 12: 28.}
    for i, at in enumerate(np.arange(seen - 1.6, seen, .1)):
        talk(scene, at, .1)
        if i in said:
            scene.toward(at + .05, said[i], True)
        (voice,) = scene.at(at + .09, AHEAD, MODES).voices
        assert voice.again is None and (voice.bearing is None or i >= 5)
    for at in np.arange(seen, seen + .3, .1):  # and when it says so again and again, that is somebody
        talk(scene, at, .1)
        scene.toward(at + .05, -44., True)
    (voice,) = scene.at(at + .09, AHEAD, MODES).voices
    assert voice.again == voice.bearing == pytest.approx(-48, abs=6)


def test_a_television_that_never_pauses_costs_no_more_the_longer_it_is_on(scene):
    """Every look at the scene weighs all that is kept, between two steps of the motors."""
    for at in np.arange(101., 161., .1):
        talk(scene, at, .1)
        scene.toward(at, 50. if at < 141 else -40., True)
    assert len(scene.lines) == 1 and len(scene.lines[0].headings) <= 300
    (voice,) = scene.at(at, AHEAD, MODES).voices
    assert voice.bearing == pytest.approx(-44, abs=8)  # and somebody who has moved is where they are now


# What Loopy does


def wonders(cue, **more):
    return [(r.skill, r.about, r.bearing) for r in react(Context((cue,), **more)).reactions if r.phase == "start"]


def test_it_cocks_its_head_to_hear_which_side_only_when_that_can_tell_and_once_in_a_while():
    voice = Cue("voice_offscreen", .5, "speaker", 24., 1., .8, other=156.)
    assert wonders(voice) == [("tilt", "sound", 20.)] == wonders(voice, recent=(("tilt", "sound", WONDER_S + 1),))
    far = Cue("voice_offscreen", .5, "speaker", 50., 1., .8, other=130.)
    assert all(bearing in (None, 50.) for _, _, bearing in wonders(far, facing=45.))  # no room to turn on, and it does not turn away from a voice to hear it better
    for more in (dict(recent=(("tilt", "sound", 5.),)), dict(stays=True), dict(company=("p1", 10.)), dict(doing=Doing("tilt", 1.5, 1.)), dict(facing=-20.)):
        assert ("tilt", "sound") not in [r[:2] for r in wonders(voice, **more)], more
    assert not wonders(voice, held=True)
    once = Cue("odd_sound", .5, "sound", 24., .8, .8, other=156.)
    assert len(wonders(once)) > 1 and wonders(Cue("odd_sound", .5, "sound", 24., .8, .8, 1, other=156.)) == [("tilt", "sound", 20.)]


@pytest.mark.parametrize("facing, bearing, seen", [(43., -175., 185.), (-43., 175., -185.), (43., -40., -40.), (0., 150., 150.)])
def test_what_is_straight_behind_stays_on_the_side_to_which_it_has_turned(facing, bearing, seen):
    reader = Reader(SimpleNamespace(persona="at_home", modes=MODES, speech=(), events=(), seed=0), None, lambda *a: ("chat", .3, .9))
    voice = Voice("voice 1", "and then", 1.5, 0., bearing, "", "", False, bearing)
    context, _ = reader(Perceived(5., "at_home", MODES, (facing, -8.), [], [Heard(.7, "an odd noise", .8, "", bearing, "loud", False, 0)], [voice], [], [], None, False, .7), Log())
    assert {c.kind for c in context.cues} >= {"odd_sound", "voice_offscreen"} and {c.bearing for c in context.cues} == {seen}


@pytest.mark.parametrize("kind", ["bang", "odd_sound", "alarm", "voice_offscreen"])
@pytest.mark.parametrize("repeats", [0, 1, 2, 3])
def test_every_noise_has_an_answer_when_nobody_knows_where_it_was(kind, repeats):
    assert react(Context((Cue(kind, .5, "sound", None, .8, .8, repeats),), company=("p1", 4.))).reactions


class Array:
    """Four microphones in a line across the head, asked ten times a second about somebody at ``room``."""

    def __init__(self, p, v, room):
        self.p, self.v, self.room, self.began = p, v, room, time.monotonic()
        self.asked = asyncio.create_task(self._ask())
        v.ears.talking = True

    async def _ask(self):
        for i in range(70):
            at = time.monotonic() - .39
            rows = [row for t, row in p_rows(self.p) if t <= at]
            roll, yaw = (rows[-1][ROLL], rows[-1][YAW]) if rows else (0., 0.)
            fault = {2: 0., 5: 27.}.get(i % 8)
            self.p.policy.offer_direction(says(self.room, yaw, roll) if fault is None else fault, i % 3 > 0)
            await asyncio.sleep(.1)
        self.v.ears.talking = False


def p_rows(p):
    return zip(p.robot.times, p.robot.rows, strict=False)


@pytest.mark.parametrize("room, people, tilts", [(-160., {}, 1), (-130., dict(p1=14.), 0), (-45., dict(p1=14.), 0)])
def test_it_finds_out_whether_a_voice_is_behind_and_turns_there(bank, virtual, room, people, tilts):  # noqa: F811
    """With one tilt when it sees that nobody is where the voice seems to be. Far to one side it just looks, which tells as well."""
    async def run():
        async with visit(bank, Crowd(**people)) as (p, v):
            await asyncio.sleep(2.)
            at = time.monotonic()
            voice = Array(p, v, room)
            await asyncio.sleep(6.5)
            did = [(r["skill"], r["about"]) for r in v.mind.log.issued if r["phase"] in ("start", "revise") and r["t"] + v.mind.began >= at]
            assert did.count(("tilt", "sound")) == tilts, did
            told = v.mind.scene.at(time.monotonic(), AHEAD, MODES).voices[-1]
            assert told.bearing == pytest.approx(room, abs=15) and told.other is None
            rows = p.robot.since(at)
            assert rows[:, YAW].min() < -35 and rows[:, BODY].min() < -10 and rows[:, YAW].max() < 35, did
            await voice.asked

    virtual(run())


def test_told_to_be_still_it_does_not_even_tilt_its_head(bank, virtual):  # noqa: F811
    async def run():
        async with visit(bank, Crowd(p1=6.)) as (p, v):
            await asyncio.sleep(2.)
            p.ask("Hold your head still.", hold_across_interruptions=True)
            await asyncio.sleep(1.)
            at = time.monotonic()
            voice = Array(p, v, -130.)
            await asyncio.sleep(5.)
            assert np.ptp(p.robot.since(at)[:, [ROLL, YAW]], axis=0).max() < 1.5
            assert not [r for r in v.mind.log.issued if r["phase"] == "start" and r["t"] + v.mind.began >= at and r["about"] in ("sound", "speaker")]
            await voice.asked

    virtual(run())
