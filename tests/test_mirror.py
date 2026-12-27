"""Keeping company: what the layer adds for a scripted person, seen late and with jitter, through the production writer."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.motion.expression import FIELDS
from loopy.motion.mirror import Look, Mirror
from loopy.motion.motion_stream import ACCEL, SPEED
from tests.test_motion_stream import (
    DT,
    KEYS,
    PITCH,
    ROLL,
    SHELL,
    STARTER,
    YAW,
    Robot,
    StarterBank,
    reaction,
)

LAG, FPS = .42, 15  # a picture's age when it is used
Y = FIELDS.index("y")


def bump(t, start, stay, rise=.4):
    """0 to 1 and back."""
    u = min(1., max(0., min((t - start) / rise, (start + 2 * rise + stay - t) / rise)))
    return u * u * (3 - 2 * u)


def nods(t, start, count, pace=1.2):
    u = (t - start) * pace
    return (1 - math.cos(2 * math.pi * u)) / 2 if 0 < u < count else 0.


class Person:
    """Somebody whose head does ``path(t) -> dict`` over an unknown resting pose, seen by a jittery tracker."""

    def __init__(self, path, name="p1", jitter=1., seed=0, side=0.):
        self.path, self.name, self.jitter, self.rng, self.k, self.home = path, name, jitter, np.random.default_rng(seed), 0, side

    def seen(self, mirror, now):
        while self.k / FPS + LAG <= now + 1e-9:
            t, noise = self.k / FPS, self.jitter * self.rng.normal(0, (.8, 1., .6, .008, .03))
            p = {k: self.path(t).get(k, 0.) for k in ("roll", "pitch", "yaw", "side", "near")}
            mirror.see(self.name, Look(t, p["roll"] + 3 + noise[0], p["pitch"] - 5 + noise[1], p["yaw"] + noise[2],
                                       self.home + p["side"] + noise[3], (.9 - p["near"]) * math.exp(noise[4])))
            self.k += 1


def company(seconds, *people, act=None, who="p1", robot=None, lead=False, steady=True, up=None):
    robot = robot or Robot()
    mirror = robot.stream.mirror
    mirror.who, mirror.lead = who, lead
    if steady:
        mirror.rng.random, mirror.rng.uniform = lambda: .5, lambda low, high: (low + high) / 2  # no movement is missed

    def step(now):
        for p in people:
            p.seen(mirror, now)
        if act:
            act(now)
    robot.run(seconds, step, *([] if up is None else [lambda now: {who: (now, 0., -up)}]))  # degrees up to their face
    return robot, np.array(robot.rows)


def peaks(x, step):
    """How often a signal has gone up and come back by ``step``."""
    count, low, high, up = 0, x[0], x[0], True
    for v in x:
        low, high = min(low, v), max(high, v)
        if up and high - v > step:
            count, up, low = count + 1, False, v
        elif not up and v - low > step:
            up, high = True, v
    return count


@pytest.mark.parametrize("side", [-1, 1])
def test_a_tilt_is_followed_a_moment_later_smaller_and_to_the_side_a_mirror_would_show(side):
    _, rows = company(8, Person(lambda t: dict(roll=side * 16 * bump(t, 3., 1.2))))
    roll = side * rows[:, ROLL]
    begins = np.argmax(roll > 4) * DT
    assert 3.4 < begins < 4.1 and 7 < roll.max() < 15
    assert abs(roll[:150]).max() < 1.5 and abs(roll[-50:]).max() < 1.5  # it settles when they do


def test_nods_and_shakes_come_back_as_often_as_they_were_made():
    _, rows = company(9, Person(lambda t: dict(pitch=16 * nods(t, 2.5, 3), yaw=15 * math.sin(2 * math.pi * (t - 6)) * (6 < t < 8))))
    assert peaks(rows[:300, PITCH], 4) == 3 and np.ptp(rows[:125, PITCH]) < 2
    assert peaks(rows[300:, YAW], 4) == 2


@pytest.mark.parametrize("up", [8., 18.])
def test_a_tilt_has_room_beside_somebody_tall_too(up):
    """With the chin up the back of the head nears the shell, unless the head comes forward."""
    tilting = Person(lambda t: dict(roll=16 * bump(t, 4., 1.5) - 16 * bump(t, 8., 1.5)))
    robot = Robot()
    robot.stream.react(0., reaction("look", about="p1"))
    _, rows = company(12, tilting, robot=robot, up=up)
    assert abs(rows[150:200, PITCH].mean() + up) < 4 and np.ptp(rows[200:550, ROLL]) > 24


@pytest.mark.parametrize("mood, moves", [("calm", 10), ("tender", 4.5)])  # it follows somebody sad less far
def test_it_listens_without_taking_its_eyes_off_the_face_or_ceasing_to_move_with_it(mood, moves):
    tilting = Person(lambda t: dict(roll=16 * bump(t, 5., 1.5)))
    def act(now):
        if abs(now - 3.) < DT / 2:
            robot.stream.react(now, reaction("listen", about="p1", mood=mood))
    robot = Robot()
    robot.stream.react(0., reaction("look", about="p1"))
    _, rows = company(8, tilting, robot=robot, act=act, up=12.)
    assert rows[200:, PITCH].max() < 1 and np.ptp(rows[230:400, ROLL]) > moves


def test_with_company_it_sits_up_and_a_nod_drops_the_head_where_a_room_can_see_it():
    nodding, z = Person(lambda t: dict(pitch=12 * (nods(t, 5., 2) + nods(t, 8., 2)))), FIELDS.index("z")
    _, rows = company(12, nodding)
    alone, _ = company(1, who="")
    assert np.median(rows[150:240, z]) > .006  # they sit still, and it is all attention
    eyes = .95 * rows[250:550, PITCH] - 1200 * rows[250:550, z]  # pixels they move down in a picture of the whole robot
    assert np.ptp(eyes) > 1.5 * .95 * np.ptp(rows[250:550, PITCH]) and peaks(eyes, 8) == 4
    assert abs(alone.stream.sample(1.)[z]) < .003


def test_swaying_and_leaning_take_the_whole_head_along():
    _, rows = company(14, Person(lambda t: dict(side=.08 * math.sin(math.pi * (t - 3) / 2) * (3 < t < 7), near=.28 * bump(t, 9, 1.5, .7))))
    left = slice(round(4.1 / DT), round(5 / DT))
    assert rows[left, Y].max() > .003 and rows[left, ROLL].min() < -1.5  # to Loopy's left, and leaning that way
    assert rows[round(10 / DT):round(12 / DT), KEYS.index("x") + 2].max() > .004


def together(them, us):
    """1 if two signals rise and fall as one, -1 if one falls while the other rises. The head is where it was sent 0.2 s later."""
    late = round(.2 / DT)
    return np.corrcoef(them[late:], us[:-late])[0, 1]


@pytest.mark.parametrize("axis, size, beat", [("roll", 10, 1.1), ("roll", 10, 1.6), ("roll", 10, 2.), ("side", .07, 1.5), ("pitch", 7, .9)])
def test_somebody_who_moves_to_a_rhythm_is_joined_and_not_answered(axis, size, beat):
    def path(t):
        return {axis: size * math.sin(2 * math.pi * (t - 2) / beat) * (2 < t < 12)}
    robot, rows = company(16, Person(path))
    them, us = np.array([path(k * DT)[axis] for k in range(len(rows))]), rows[:, FIELDS.index("y") if axis == "side" else FIELDS.index(axis)]
    dancing = slice(round(7.5 / DT), round(12 / DT))
    assert together(them[dancing], us[dancing]) > .8
    assert np.ptp(us[round(14.5 / DT):]) < .15 * np.ptp(us[dancing]) and robot.stream.mirror.partner.beat is None  # and stops when they do


def test_the_quicker_the_camera_the_closer_it_follows():
    def lag(age):
        mirror, roll, times = Mirror(), [], np.arange(0., 18., .02)
        mirror.who, mirror.rng.random, mirror.rng.uniform = "p1", lambda: .5, lambda low, high: 0.
        for k, now in enumerate(times):
            if k % 3 == 0:
                mirror.see("p1", Look(now - age, 16 * bump(now - age, 12., 2.), 0., 0., 0., 1.), now)
            roll.append(mirror.rows(now + np.arange(3) * DT)[0, ROLL])
        return times[np.argmax(np.array(roll) > max(roll) / 2)] - 12.2
    quick, slow = lag(.22), lag(.55)
    assert .1 < quick < .36 and slow - quick == pytest.approx(.33, abs=.08)


def test_a_change_of_pace_is_followed():
    def path(t):
        return dict(roll=10 * math.sin(2 * math.pi * (t / 1.8 if t < 9 else 5 + (t - 9) / 1.2)))
    _, rows = company(18, Person(path))
    them = np.array([path(k * DT)["roll"] for k in range(len(rows))])
    assert all(together(them[a:b], rows[a:b, ROLL]) > .8 for a, b in ((350, 450), (650, 900)))


def test_people_who_only_talk_are_seldom_taken_to_have_a_rhythm():
    found = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        moves = [(t, rng.uniform(.25, .7), rng.choice(("roll", "pitch", "yaw")), rng.normal(0, 9)) for t in np.cumsum(rng.exponential(1.1, 40))]
        person, mirror = Person(lambda t, moves=moves: {k: sum(s * math.exp(-((t - at) / w)**2) for at, w, a, s in moves if a == k) for k in ("roll", "pitch", "yaw")}), Mirror()
        mirror.who = "p1"
        for k in range(300):
            person.seen(mirror, .1 * k)
            found.append(mirror.partner is not None and mirror.partner.beat is not None)
    assert np.mean(found) < .12


def test_somebody_who_sits_still_is_left_in_peace_however_the_track_jitters():
    robot = Robot()
    added = []
    company(20, Person(lambda t: dict(), jitter=.6), robot=robot, act=lambda now: added.append(robot.stream.plan.company[13, 0] if robot.stream.plan else np.zeros(9)))
    added = abs(np.array(added))
    assert added[:, [ROLL, PITCH, YAW]].max() < 1. and np.sqrt((added[:, :3]**2).mean()) < .2


def test_hushed_it_stays_as_it_is_and_neither_goes_on_nor_back():
    tilts = Person(lambda t: dict(roll=14 * bump(t, 4., 1.5)), jitter=0.)
    robot, _ = company(5.6, tilts)
    robot.stream.hushed, there = True, robot.rows[-1][ROLL]
    robot, rows = company(1.5, tilts, robot=robot)
    assert abs(there) > 5 and np.ptp(rows[-50:, ROLL]) < 2.5
    robot.stream.hushed = False
    robot, rows = company(2.5, tilts, robot=robot)
    assert abs(rows[-1, ROLL]) < abs(there) - 4


def works_at_the_desk(t):
    """Chin down to the keyboard for two seconds of every five, and a little to and fro all the time."""
    return dict(pitch=22 * sum(bump(t, 5 * i, 2.) for i in range(2, 9)) + 2 * math.sin(1.9 * t), roll=3.5 * math.sin(.8 * t), yaw=4 * math.sin(1.1 * t), side=.03 * math.sin(.5 * t))


def test_beside_somebody_who_works_it_comes_to_rest():
    robot = Robot()
    added = []
    company(45, Person(works_at_the_desk), robot=robot, act=lambda now: added.append(robot.stream.plan.company[13, 0] if robot.stream.plan else np.zeros(9)))
    pitch = np.array(added)[:, PITCH]
    looks = [np.ptp(pitch[round((5 * i + .5) / DT):round((5 * i + 5) / DT)]) for i in range(2, 9)]
    assert looks[0] > 8 and max(looks[4:]) < 5 and looks[-1] < .25 * looks[0], looks  # the first may be nods. After that they are only working
    speed = np.sqrt((np.diff(np.array(added)[round(20 / DT):, :3], axis=0)**2).sum(axis=1)) / DT
    assert (speed < 3).mean() > .75


@pytest.mark.parametrize(("what", "axis", "size"), [("roll", ROLL, .85), ("pitch", PITCH, .72), ("yaw", YAW, .85)])
def test_after_a_quiet_while_a_tilt_a_nod_and_a_shake_are_given_back_as_large_and_as_soon(what, axis, size):
    def gesture(t, at):
        if what == "roll":
            return 14 * bump(t, at, 1.5)
        return 13 * nods(t, at, 2) * (1 if what == "pitch" else math.cos(math.pi * int((t - at) * 1.2)))

    def answer(at):
        found = [np.array(company(at + 5, Person(lambda t: {what: gesture(t, at)}, seed=seed))[1])[round(at / DT):, axis] for seed in range(3)]
        found = [abs(x - x[0]) for x in found]
        return np.mean([x.max() for x in found]), np.mean([np.argmax(x > .5 * x.max()) * DT for x in found])
    soon, late = answer(3.5), answer(25.)
    assert late[0] > size * soon[0] and late[1] < soon[1] + .15, (soon, late)


def test_after_an_hour_of_work_a_nod_that_goes_on_is_followed_all_the_same():
    _, rows = company(50, Person(lambda t: works_at_the_desk(t) if t < 42 else dict(pitch=16 * nods(t, 44, 3))))
    pitch = rows[round(44.5 / DT):, PITCH]
    assert peaks(pitch, 7) >= 2


@pytest.mark.parametrize("away, name", [(60., "p1"), (60., "p2"), (20., "p1")])  # the tracker knows them again, or does not
def test_whoever_comes_back_is_met_as_if_for_the_first_time(away, name):
    """It had tired of their looks down. While it only looked elsewhere itself, nobody has gone."""
    comes, looks = 40 + away, 45 + away
    before, after = Person(works_at_the_desk), Person(lambda t: dict(pitch=20 * bump(t, looks, 1.5)), name)
    robot, added = Robot(), []

    def act(now):
        robot.stream.mirror.who = "p1" if now < 40 else name if now > comes else ""
        added.append(robot.stream.plan.company[13, 0, PITCH] if robot.stream.plan else 0.)
    gone = SimpleNamespace(seen=lambda mirror, now: before.seen(mirror, now) if now < 40 else None)
    back = SimpleNamespace(seen=lambda mirror, now: after.seen(mirror, now) if now > comes else setattr(after, "k", round(now * FPS)))
    company(looks + 4, gone, back, robot=robot, act=act)
    followed = np.ptp(added[round(looks / DT):])
    assert followed > 8 if away > 45 else followed < 6, followed


def test_a_picture_or_two_that_go_wrong_move_nothing():
    class Blurred(Person):
        def seen(self, mirror, now):
            if self.k % 60 == 45:  # the chin seems to drop by forty degrees
                self.path = lambda t, plain=self.path: dict(pitch=40., yaw=15.)
                super().seen(mirror, now)
                self.path = lambda t: {}
            else:
                super().seen(mirror, now)
    robot = Robot()
    added = []
    company(20, Blurred(lambda t: {}, jitter=.5), robot=robot, act=lambda now: added.append(robot.stream.plan.company[13, 0, :3] if robot.stream.plan else np.zeros(3)))
    assert abs(np.array(added)).max() < 1.


def test_it_does_not_bob_when_they_look_elsewhere_for_a_moment():
    robot = Robot()

    def act(now):
        robot.stream.mirror.who = "p1" if now < 6 or now % 2 < 1.4 else ""  # their face is turned away now and then
    _, rows = company(16, Person(lambda t: {}), robot=robot, act=act)
    assert np.ptp(rows[round(6 / DT):, KEYS.index("z") + 2]) < .004


def test_nobody_to_follow_and_no_strength_mean_no_company():
    busy = dict(roll=16, pitch=12)
    robot, rows = company(5, Person(lambda t: {k: v * bump(t, 2, 1) for k, v in busy.items()}), who="")
    assert abs(rows[:, ROLL]).max() < 1.5
    robot.stream.mirror.who, robot.stream.mirror.strength = "p1", 0.
    assert not robot.stream.mirror.rows(np.arange(2.5, 3.5, DT)).any()


def test_only_the_person_it_is_with_is_followed():
    _, rows = company(8, Person(lambda t: dict(roll=16 * bump(t, 2, 1))), Person(lambda t: dict(roll=-16 * bump(t, 5, 1)), "p2", side=.5))
    assert rows[:250, ROLL].max() > 7 and rows[250:, ROLL].min() > -1.5


@pytest.mark.parametrize("first", ["p1", "p2"])
def test_somebody_nearer_never_takes_over_what_is_known_of_another(first):
    mirror = Mirror()
    mirror.who = "p1"
    one, two = Person(lambda t: dict(roll=16 * bump(t, 2, 9))), Person(lambda t: dict(roll=-16 * bump(t, 2, 9)), "p2", side=.12)
    for k in range(1, 45):
        for person in sorted((one, two) if k > 25 else (one,), key=lambda p: p.name != first):
            person.seen(mirror, k / 10 + LAG)
    assert set(mirror.people) == {"p1", "p2"} and mirror.partner.last.roll > 10


@pytest.mark.parametrize("call", ["stop", "hold"])
def test_stops_and_holds_end_it_on_the_next_tick(call):
    robot, before = company(3.2, Person(lambda t: dict(pitch=16 * nods(t, 1.5, 9), roll=16 * bump(t, 1.5, 9))))
    getattr(robot.stream, call)(robot.now)
    person = Person(lambda t: dict(pitch=16 * nods(t, 1.5, 9), roll=16 * bump(t, 1.5, 9)))
    _, rows = company(2., person, robot=robot)
    after = rows[len(before) - 2:]
    speed = abs(np.diff(after[:, [ROLL, PITCH]], axis=0)) / DT
    assert speed.max() < 1.2 * speed[0].max() and speed[8:].max() < .5 * speed[0].max()  # it slows down from there
    assert abs(np.diff(after[25:, SHELL], axis=0)).max() < 1e-9


def test_a_requested_gesture_is_played_as_if_nobody_were_there():
    def nod(stream):
        return lambda now: abs(now - 3) < DT / 2 and stream.react(now, reaction("nod"), asked="")
    alone, there = Robot(), Robot()
    company(5.2, robot=alone, act=nod(alone.stream))
    company(5.2, Person(lambda t: dict(roll=16 * bump(t, 2.6, 5))), robot=there, act=nod(there.stream))
    during = slice(round(3.45 / DT), round(4.4 / DT))
    np.testing.assert_allclose(np.array(there.rows)[during, :3], np.array(alone.rows)[during, :3], atol=1.)


def test_a_gesture_takes_over_the_axes_it_uses_and_leaves_the_others():
    robot, shares = Robot(), []
    company(4, Person(lambda t: dict(roll=16 * bump(t, 2.2, 5))), robot=robot,
            act=lambda now: (abs(now - 3) < DT / 2 and robot.stream.react(now, reaction("nod")), shares.append(robot.stream._share(robot.stream.plan.acts[13])) if robot.stream.plan else None))
    nodding = shares[round(3.5 / DT)]
    assert nodding[PITCH] < .3 and nodding[ROLL] > .9
    assert robot.rows[round(3.6 / DT)][ROLL] > 6


def test_a_tender_mood_makes_it_slower_and_smaller():
    def sized(mood):
        robot = Robot()
        _, rows = company(8, Person(lambda t: dict(roll=17 * bump(t, 3, 1.2))), robot=robot, act=lambda now: now == 0 and robot.stream.react(now, reaction("look", mood=mood, bearing=0.)))
        roll = rows[:, ROLL] - rows[140, ROLL]
        return roll.max(), (np.clip(roll, 0, None) * np.arange(len(roll))).sum() / np.clip(roll, 0, None).sum() * DT
    (plain, soon), (tender, later) = sized("calm"), sized("tender")
    assert .3 * plain < tender < .7 * plain and later > soon + .1


def test_it_never_drives_the_head_into_the_shell_or_past_a_limit():
    def wild(t):
        return dict(roll=35 * math.sin(5 * t), pitch=30 * math.sin(7 * t), yaw=40 * math.sin(4 * t), side=.2 * math.sin(2 * t), near=.3 * math.sin(3 * t))
    robot, due = Robot(), [1.]

    def act(now):
        if now >= due[0]:
            due[0] += 1.7
            robot.stream.react(now, reaction(["look", "nod", "laugh", "look"][int(now) % 4], bearing=50. * (-1)**int(now)))
    _, rows = company(25, Person(wild), robot=robot, act=act)
    asked = np.array(robot.asked)
    np.testing.assert_allclose(rows[:, SHELL], asked[:, SHELL], atol=1e-9)  # the writer had nothing to correct
    assert (abs(np.diff(asked, axis=0)) <= SPEED * DT + 1e-6).all() and (abs(np.diff(asked, 2, axis=0)) <= ACCEL * DT**2 + 1e-6).all()
    assert robot.stream.stats["settled"] == 0 and np.ptp(rows[:, ROLL]) > 4


def test_the_ears_carry_a_voice_and_not_a_noise():
    def ears(speech):
        robot = Robot()
        mirror = robot.stream.mirror
        rows = robot.run(4, lambda now: mirror.hear(now, -25. - 12 * (math.sin(8 * now) < 0) if now > 2 else -60., speech, 0.))
        return rows[:, FIELDS.index("left")]
    voice, noise = ears(.95), ears(.02)
    assert np.ptp(voice[110:]) > 8 and np.ptp(noise[110:]) < 6
    assert voice[:100].max() < voice[110:].max()


def test_coupling_tells_company_from_two_people_minding_their_own_business():
    def moves(t):
        return dict(roll=15 * math.sin(1.9 * t) * (math.sin(.7 * t) > 0), pitch=14 * nods(t % 5, 1, 2))
    robot, _ = company(14, Person(moves))
    assert robot.stream.mirror.coupling.following > .5
    alone = company(14, Person(moves), who="somebody else")[0].stream.mirror
    assert alone.coupling == (0., 0.)


@pytest.mark.parametrize("answers", [True, False])
def test_after_good_company_it_tries_something_and_notices_whether_it_is_taken_up(answers):
    robot = Robot()
    mirror = robot.stream.mirror

    def moves(t):
        out = dict(roll=15 * bump(t, 1.5, .4) - 15 * bump(t, 4., .4) + 14 * bump(t, 6.5, .4) - 14 * bump(t, 8.5, .4))
        led = mirror.led
        if answers and led:
            axis = dict(tilt="roll", nod="pitch")[led.kind]
            out[axis] = out.get(axis, 0.) + (13 * led.side * bump(t, led.at + .8, .5) if led.kind == "tilt" else 14 * nods(t, led.at + .8, 2))
        return out
    company(20, Person(moves), robot=robot, lead=True)
    assert mirror.led is not None and mirror.led.at > 6
    assert (mirror.led.taken_at is not None) == answers
    if answers:
        assert .8 < mirror.led.taken_at - mirror.led.at < 3.5


@pytest.mark.parametrize("strength", [0., 1.])
def test_asked_to_copy_it_goes_along_at_once_and_fully_and_does_nothing_twice(strength):
    """In Play and in the gym ``strength`` is 0 while a request has the body."""
    person, robot = Person(lambda t: dict(pitch=13 * nods(t, 4., 2), roll=-14 * bump(t, 8., 1.))), Robot()
    robot.stream.mirror.strength = strength
    _, rows = company(13, person, robot=robot, act=lambda now: abs(now - 3.) < DT / 2 and robot.stream.react(now, reaction("copy_head"), asked=""))
    assert abs(rows[:round(4.4 / DT), :3]).max() < 3
    nodding, tilting = rows[round(4.4 / DT):round(6.6 / DT), PITCH], rows[round(8.4 / DT):round(11 / DT), ROLL]
    assert peaks(nodding, 6) == 2 and np.argmax(nodding > 5) * DT + .4 < 1.  # they nod for 1.7 s
    assert tilting.min() < -11 and np.argmax(tilting < -5) * DT + .4 < 1.  # and tilt for 1.8
    assert abs(rows[round(6.9 / DT):round(8.3 / DT), PITCH]).max() < 4 and abs(rows[round(11.2 / DT):, ROLL]).max() < 4


@pytest.mark.parametrize("asked", ["", None])
@pytest.mark.parametrize("strength", [0., 1.])
def test_only_a_movement_that_going_along_has_not_shown_is_given_back_larger(asked, strength):
    person, robot = Person(lambda t: dict(pitch=11 * nods(t, 1.5, 2))), Robot()
    robot.stream.mirror.strength = strength
    _, rows = company(8, person, robot=robot, act=lambda now: abs(now - 4.1) < DT / 2 and robot.stream.react(now, reaction("copy_head", mood="playful"), asked=asked))
    after = rows[round(4.2 / DT):, PITCH]
    if strength:
        assert peaks(rows[:round(4.2 / DT), PITCH], 5) == 2 and np.ptp(after) < 4
    else:
        assert peaks(after, 6) == 2 and np.ptp(after) > 13 and abs(rows[-10:, PITCH]).max() < 4


def test_whoever_was_named_is_copied_and_nobody_takes_their_place():
    robot = Robot()
    mirror = robot.stream.mirror
    mirror.names = dict(p1="p1", p2="p2", p7="p2")  # the tracker has lost them once already
    one, two = Person(lambda t: dict(roll=16 * bump(t, 4., 1.) + 16 * bump(t, 9., 1.))), Person(lambda t: dict(roll=-16 * bump(t, 6., 1.)), "p2", side=.5)
    two_leaves = SimpleNamespace(seen=lambda mirror, now: now < 8.5 and two.seen(mirror, now))
    _, rows = company(12, one, two_leaves, robot=robot, act=lambda now: any(abs(now - at) < DT / 2 for at in (3., 5.5, 8.6, 9.2)) and robot.stream.react(now, reaction("copy_head", about="p7"), asked=""))
    assert mirror.who == "p1" and mirror.copying == "p2"
    assert abs(rows[round(4. / DT):round(6.2 / DT), ROLL]).max() < 2 and rows[round(6.4 / DT):round(8.4 / DT), ROLL].min() < -10
    assert abs(rows[round(9.2 / DT):, ROLL]).max() < 2  # they have gone, and it waits
    robot.stream.react(robot.now, reaction("nod"), asked="")
    assert mirror.copying is None and mirror.partner is mirror.people["p1"]


def test_when_the_game_is_over_company_goes_on_by_itself():
    robot, person = Robot(), Person(lambda t: dict(roll=14 * bump(t, 4.2, 1.), yaw=16 * math.sin(2 * math.pi * (t - 7)) * (7 < t < 9)))
    def act(now):
        for at, phase, asked in ((2., "start", ""), (4., "finish", None)):
            if abs(now - at) < DT / 2:
                robot.stream.react(now, reaction("copy_head", phase=phase), asked=asked, keep=("yaw",))
    _, rows = company(10, person, robot=robot, act=act)
    assert robot.stream.mirror.copying is None
    assert rows[round(4.6 / DT):round(6.4 / DT), ROLL].max() > 8 and np.ptp(rows[round(7 / DT):, YAW]) > 10


def test_copying_leaves_alone_what_it_was_asked_to_leave_alone():
    robot, person = Robot(), Person(lambda t: dict(yaw=18 * math.sin(2 * math.pi * (t - 4)) * (4 < t < 6), roll=16 * bump(t, 6.5, 1.)))
    _, rows = company(9, person, robot=robot, act=lambda now: abs(now - 3.) < DT / 2 and robot.stream.react(now, reaction("copy_head"), asked="", keep=("yaw", "pitch")))
    assert np.ptp(rows[round(3 / DT):, YAW]) < 1.5 and rows[:, ROLL].max() > 10


@pytest.mark.parametrize("skill", ["listen", "look", "perk_up", "think"])
def test_while_somebody_tilts_a_small_gesture_has_no_tilt_of_its_own(skill):
    def tilted(side, at, seed):
        robot = Robot(StarterBank(STARTER), seed=seed)
        robot.stream.react(0., reaction("look", about="p1"))
        _, rows = company(6.4, Person(lambda t: dict(roll=side * 16 * bump(t, 3., 2.))), robot=robot,
                          act=lambda now: abs(now - at) < DT / 2 and robot.stream.react(now, reaction(skill, about="p1", mood="calm")))
        return rows[round(4.6 / DT):round(5.6 / DT), ROLL]
    for seed, at in enumerate((3.5, 4., 3.8)):  # as they begin, and in the middle
        left, right = (tilted(side, at, seed) for side in (-1, 1))
        assert left.max() < -6 and right.min() > 6 and abs(left + right).max() < 5, (left, right)


def test_a_small_movement_may_be_overlooked_and_a_large_one_never_is():
    def tilts(size, luck):
        robot = Robot()
        robot.stream.mirror.rng.random = lambda: luck
        _, rows = company(8., Person(lambda t: dict(roll=size * bump(t, 4., 1.2)), jitter=.3), robot=robot, steady=False)
        return rows[:, ROLL].max()
    assert tilts(10., 0.) < .75 * tilts(10., .5) and tilts(20., 0.) > .8 * tilts(20., .5)


def test_an_answered_movement_is_not_answered_twice():
    mirror = Mirror()
    mirror.who = "p1"
    person = Person(lambda t: dict(roll=14 * bump(t, 2, .5)))
    clips = []
    for k in range(60):
        person.seen(mirror, k / 10)
        clips += [mirror.turn(k / 10)]
    clips = [c for c in clips if c]
    assert len(clips) == 1 and clips[0].lead == "roll" and clips[0].sample(0.)[ROLL] == pytest.approx(0, abs=.5) == clips[0].sample(9.)[ROLL]


@pytest.mark.parametrize("gaps", [(.5, .5, .25, .25), (.4, .8), (.3, .3, .6, .3, .3)])
def test_a_rhythm_comes_back_with_as_many_beats_and_the_same_gaps(gaps):
    robot = Robot()
    mirror, taps = robot.stream.mirror, 1. + np.cumsum([0., *gaps])

    def hear(now):
        near = np.min(abs(taps - now)) < DT / 2
        mirror.hear(now, -20. if near else -50., .05, 14. if near else 0.)
        if abs(now - taps[-1] - .5) < DT / 2:
            robot.stream.react(now, reaction("copy_rhythm", mood="playful"))
    rows = robot.run(taps[-1] + sum(gaps) + 3, hear)[round((taps[-1] + .5) / DT):]
    hits = []
    for ear in (rows[:, FIELDS.index("left")], -rows[:, FIELDS.index("right")]):  # they take turns
        hits += [i for i in range(10, len(ear) - 10) if ear[i] == ear[i - 10:i + 11].max() and ear[i] - max(ear[i - 10:i].min(), ear[i + 1:i + 11].min()) > 4]
    hits = sorted(i for i in hits if i - 1 not in hits)
    assert len(hits) == len(gaps) + 1
    np.testing.assert_allclose(np.diff(hits) * DT, gaps, atol=.05)
