"""No creeping: a slow way is rested out and gone in one go, and whatever is quick stays as it is."""

import math

import numpy as np
import pytest

from loopy.motion import glide
from loopy.motion.expression import FIELDS
from loopy.motion.motion_stream import ACCEL, CARRY_S, EARS, SPEED, Beat, MotionStream
from loopy.motion.stream_body import StreamBody
from loopy.runtime.arguments import parser, validate_args
from tests.test_mirror import Person, company
from tests.test_motion_stream import (
    DT,
    PITCH,
    SHELL,
    STARTER,
    Robot,
    StarterBank,
    reaction,
    wander,
)

Z = 8


@pytest.fixture(scope="module")
def size():
    return Robot(glide="all").stream.glide.size


def speeds(rows, size):
    return size(np.diff(rows, axis=0)) / DT


def goes(rows, size):
    """(first tick, last tick) of every movement of the head or the torso."""
    moves = np.r_[0, (speeds(rows, size) > .5).astype(int), 0]
    return list(zip(np.flatnonzero(np.diff(moves) == 1).tolist(), np.flatnonzero(np.diff(moves) == -1).tolist(), strict=True))


def both(how, act, seconds, **options):
    """The same with and without it."""
    out = []
    for glides in ("off", how):
        robot = Robot(glide=glides, **options)
        out.append((robot, robot.run(seconds, None if act is None else lambda now, robot=robot: act(now, robot.stream))))
    return out


def test_it_is_off_unless_somebody_asks_for_it_and_belongs_to_the_streaming_body():
    assert Robot().stream.glide is None and MotionStream.__init__.__kwdefaults__["glide"] == StreamBody.__init__.__kwdefaults__["glide"] == "off"
    assert parser().parse_args([]).glide == "off"
    with pytest.raises(ValueError, match="--glide needs --body-motion stream"):
        validate_args(parser().parse_args(["--glide", "ways"]))


@pytest.mark.parametrize("how", ["ways", "all"])
def test_another_posture_is_taken_on_in_one_go_that_ends_when_the_slow_way_would_have(how, size):
    def feels(now, stream):
        stream.carriage = ("proud", 1.) if now > 1. else None

    (_, slow), (robot, quick) = both(how, feels, 1.5 + CARRY_S)
    begun = round(1. / DT)
    way = quick[begun:, Z] - quick[begun, Z]
    there = np.flatnonzero(way > .95 * way[-1])[0] * DT
    assert way[-1] > .005 and np.flatnonzero(way > .1 * way[-1])[0] * DT > CARRY_S - glide.GO_S
    assert there == pytest.approx(np.flatnonzero(slow[begun:, Z] - slow[begun, Z] > .95 * way[-1])[0] * DT, abs=.35) and there < CARRY_S + .05
    assert size(quick[-1] - slow[-1]) < glide.OWED
    np.testing.assert_array_equal(quick[:, EARS], slow[:, EARS])  # they have their own way of not creeping


def test_after_company_she_stays_up_and_sinks_once(size):
    def leaves(how):
        robot = Robot(glide=how)
        company(6., Person(lambda t: {}, jitter=0.), robot=robot)
        robot.stream.mirror.who = ""
        return robot.run(7.)[-350:]

    slow, quick = leaves("off"), leaves("all")
    down = lambda rows: next(i for i in range(len(rows)) if rows[i, Z] < rows[0, Z] - .5 * np.ptp(rows[:, Z])) * DT  # noqa: E731
    assert np.ptp(slow[:, Z]) > .008 and np.ptp(quick[:, Z]) > .008
    assert 2. < down(slow) < 4. and down(quick) > 4.8
    halfway = quick[:, Z] < quick[0, Z] - .003
    assert (abs(np.diff(quick[:, Z]))[np.argmax(halfway):] > 1e-5).sum() * DT < 2 * glide.GO_S


def test_while_she_only_breathes_nothing_creeps_and_she_goes_on_breathing(size):
    (_, slow), (robot, quick) = both("all", None, 60.)
    slow, quick = slow[100:], quick[100:]
    creeping = lambda rows: ((speeds(rows, size) > .1) & (speeds(rows, size) < 1.5)).mean()  # noqa: E731
    assert creeping(slow) > .6 and creeping(quick) < .15
    assert (np.ptp(quick, axis=0) > .6 * np.ptp(slow, axis=0))[[0, PITCH, Z]].all() and size(quick - slow).max() < glide.OWED + 1.
    ends = goes(quick, size)
    assert 8 < len(ends) < 40 and max(b - a for a, b in ends) * DT < 2 * glide.GO_S


def test_with_ways_her_breath_in_a_pause_is_the_same_to_the_last_bit():
    (_, slow), (robot, quick) = both("ways", None, 30.)
    np.testing.assert_array_equal(slow, quick)
    assert robot.stream.glide.goes == 0


@pytest.mark.parametrize("how", ["ways", "all"])
def test_a_gesture_and_its_moment_stay_as_they_are(how, size):
    def nods(now, stream):
        if now in (6., 12.) or abs(now % 6.) < 1e-9 and now:
            stream.react(now, reaction("nod", intensity=1.))

    (_, slow), (_, quick) = both(how, nods, 24.)
    for at in (6., 12., 18.):
        k = slice(round((at + .1) / DT), round((at + 1.7) / DT))
        a, b = slow[k], quick[k]
        assert np.ptp(a[:, PITCH]) > 8 and abs(int(np.argmax(a[:, PITCH])) - int(np.argmax(b[:, PITCH]))) <= 1
        off = size(a - b)
        assert off.max() < glide.OWED + .5 and off[round(glide.JOIN_S / DT):].max() < .05


def test_a_jump_at_a_sound_comes_at_once_and_as_large_as_ever(size):
    def jumps(now, stream):
        if now and now % 5. < 1e-9:
            stream.reflex(now, "start", bearing=20.)

    (_, slow), (robot, quick) = both("all", jumps, 26.)
    for at in range(5, 26, 5):
        k = round(at / DT)
        owed = size(slow[k - 1] - quick[k - 1])
        assert np.ptp(slow[k:k + 20, Z]) > .004
        assert size((quick - quick[k - 1])[k:k + 20] - (slow - slow[k - 1])[k:k + 20]).max() < owed + .3  # nothing but what she owed is between them


def test_a_dance_is_the_same_to_the_last_digit():
    def dances(now, stream):
        if abs(now - 3.) < 1e-9:
            stream.react(now, reaction("groove", intensity=.8))

    out = []
    for how in ("off", "all"):
        robot = Robot(StarterBank(STARTER) if STARTER.exists() else None, glide=how)
        out.append(robot.run(14., lambda now, robot=robot: dances(now, robot.stream), beat=lambda now: Beat(math.floor(now / .52) * .52, .52)))
    np.testing.assert_allclose(*(rows[round(4. / DT):] for rows in out), atol=1e-9)


@pytest.mark.parametrize("seed", range(4))
def test_whatever_happens_the_writer_never_intervenes(seed):
    robot, act = Robot(glide="all"), wander(seed + 20)
    rows = robot.run(30, lambda now: act(now, robot.stream))
    np.testing.assert_allclose(rows[:, SHELL], np.array(robot.asked)[:, SHELL], atol=1e-9)
    assert (abs(np.diff(rows, axis=0)) <= SPEED * DT + 1e-6).all()
    assert (abs(np.diff(rows, 2, axis=0)) <= ACCEL * DT**2 + 1e-6).all()
    assert robot.stream.stats["slipped"] == 0


@pytest.mark.parametrize("mode", ["rest", "go", "join"])
def test_a_stop_is_as_quick_as_ever_and_comes_from_where_she_is(mode, size):
    robot = Robot(glide="all")
    robot.run(3.)
    due = iter((5., 7.))
    robot.stream.carriage = "tender", 1.
    for _ in range(3000):
        robot.run(DT, lambda now: robot.stream.react(now, reaction("look", bearing=next(due, 7.) * 3)) if mode == "join" and robot.tick % 150 == 0 else None)
        if robot.stream.glide.mode == mode and size(robot.stream.glide.at - robot.stream.glide.plan) > .5:
            break
    else:
        pytest.fail(f"never in {mode}")
    before = np.array(robot.rows[-2:])
    robot.stream.stop(robot.now)
    rows = np.vstack([before, robot.run(2.)[-100:]])
    steps = speeds(rows, size)
    assert (np.diff(steps)[1:] < .5).all()  # only slower from here on
    assert steps[8:].max() < 1e-6 and not robot.stream.glide.owes and size(rows[-1] - before[-1]) < 1.


def test_a_hold_of_some_axes_lets_the_others_make_good_what_they_owe(size):
    robot = Robot(glide="all")
    robot.stream.carriage = "proud", 1.
    robot.run(3.)
    owed = robot.stream.glide.plan - robot.stream.glide.at
    assert owed[Z] > .002
    before = np.array(robot.rows[-1])
    robot.stream.hold(robot.now, ("roll", "pitch"))
    rows = robot.run(3.)[-150:]
    assert abs(rows[:, :2] - before[:2]).max() < .3
    assert (abs(np.diff(np.vstack([before, rows]), 2, axis=0)) <= ACCEL * DT**2 + 1e-6)[:, SHELL].all() and rows[-1, Z] > before[Z] + .002


def test_while_the_loop_stands_still_a_go_does_too(size):
    robot = Robot(glide="all")
    robot.stream.carriage = "proud", 1.
    while robot.stream.glide.mode != "go" or robot.now < 3.3:
        robot.run(DT)
    robot.run(.2)
    robot.tick += 20
    rows = robot.run(1.)[-52:]
    assert speeds(rows, size).max() < 45 and robot.stream.stats["slipped"] == 0


@pytest.mark.parametrize("how", ["ways", "all"])
def test_a_blink_for_a_picture_goes_down_and_comes_back_as_it_does_without(how, size):
    """She is held for it wherever she had got to, so she owes nothing then, and it is quick."""
    dips = []
    for robot in (Robot(), Robot(glide=how)):
        robot.stream.carriage = "proud", 1.
        robot.run(3.)
        assert robot.stream.glide is None or robot.stream.glide.owes
        robot.stream.hold(robot.now, FIELDS)
        robot.run(.6)
        assert robot.stream.blink(robot.now)
        first = len(robot.rows) - 1
        rows = robot.run(1.)[first:]
        assert robot.stream.blinks is None and size(rows[-1] - rows[0]) < 1e-6
        dips.append(rows - rows[0])
    assert dips[0][:, PITCH].max() > 6. and abs(dips[1] - dips[0]).max() < 1e-6
