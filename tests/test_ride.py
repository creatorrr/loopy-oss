"""Riding along with somebody on an office chair: who glides and who does not, where they will be, and what that does to the body."""

import asyncio
import math
import time

import numpy as np
import pytest

from loopy.judgment.with_whom import RIDES, Along
from loopy.motion.mirror import Look
from loopy.motion.ride import CHAIR_S, Ride
from tests.test_live_visits import Crowd, visit
from tests.test_motion_stream import (
    BODY,
    DT,
    LEFT,
    PAST,
    PITCH,
    RIGHT,
    ROLL,
    YAW,
    Beat,
    Robot,
    reaction,
)
from tests.test_stream_body import bank, virtual  # noqa: F401

FPS, LATE = 15, .43
HIGH = .22  # metres of a head above Loopy's eyes


def ease(u):
    u = np.clip(u, 0., 1.)
    return u * u * (3 - 2 * u)


def glides(*strokes, start=0.):
    """t -> metres to Loopy's left, for strokes given as (when, where to, seconds)."""
    def at(t):
        x = start
        for when, to, lasts in strokes:
            x += (to - x) * float(ease((t - when) / lasts))
        return x
    return at


class Chair:
    """Somebody a metre away who moves as ``side(t)`` says, in metres, for a ``Ride`` or a whole engine."""

    def __init__(self, side, *, far=lambda t: 1., high=lambda t: HIGH, roll=lambda t: 0., turned=lambda t: (0., 1.), name="p1", seed=0):
        self.side, self.far, self.high, self.roll, self.turned, self.name = side, far, high, roll, turned, name
        self.rng, self.k, self.track = np.random.default_rng(seed), 0, {}

    def place(self, t):
        x, y = self.side(t), self.far(t)
        return math.degrees(math.atan2(x, y)), math.hypot(x, y)

    def seen(self, mirror, now):
        """Every picture that has arrived by now. ``turned`` is the face's yaw, None while it is hidden, and how broad the shoulders are."""
        while self.k / FPS + LATE <= now + 1e-9:
            t, (dx, dy, dz) = self.k / FPS, self.rng.normal(0, (.15, .08, .003))
            bearing, far = self.place(t)
            yaw, broad = self.turned(t)
            self.track = {self.name: (t, bearing + dx, -math.degrees(math.atan2(self.high(t), far)) + dy)}  # hair and a back are seen as well
            if yaw is not None:
                look = Look(t, self.roll(t), 0., yaw, far * math.sin(math.radians(bearing)), far * (1 + dz), broad)
                mirror.see(self.name, look, now) if hasattr(mirror, "see") and hasattr(mirror, "voice") else mirror.look(self.name, look)
            self.k += 1
        return self.track


def ride(chair, seconds, *, who="p1", head=lambda t: (0., 0., 0.)):
    """The ride by itself, with [(now, weight, where the head should go)]."""
    out, r = [], Ride()
    for now in np.arange(0., seconds, .08):
        track = chair.seen(r, now)
        r.see(now, who, track, {chair.name}, head(now))
        r.watch(now)
        rider = r.riders.get(chair.name)
        out.append((now, rider.weight(now) if rider else 0., float(rider.path(np.array([now]))[0]) if rider else 0.))
    return r, np.array(out)


def told(r):
    return [n.what for n in r.news]


# Who glides


def test_a_chair_that_rolls_is_gone_along_with_at_once_and_told_of_when_it_stops():
    r, rows = ride(Chair(glides((3., .7, 1.6))), 8.)
    now, weight, _ = rows.T
    assert not weight[now < 3.4].any() and weight[(now > 4.4) & (now < 5.)].min() > .9
    assert told(r) == ["glide"] and 4.8 < r.news[0].at < 5.6
    assert weight[-1] == 0


def walks(t):
    return HIGH + (.02 * math.sin(2 * math.pi * 1.8 * t) if 3 < t < 5.5 else 0.)


@pytest.mark.parametrize("chair", [
    Chair(glides((3., .8, 2.)), high=walks),  # goes up and down with every step
    Chair(glides((3., 2.6, 2.4)), high=lambda t: HIGH + .5 * float(ease((t - 2.6) / .8))),  # gets up and walks away
    Chair(lambda t: .08 * math.sin(2 * math.pi * .4 * t), roll=lambda t: -7 * math.sin(2 * math.pi * .4 * t)),  # sways
    Chair(glides((3., .2, .8), (5., 0., .8)), roll=lambda t: -14 * float(ease((t - 3.) / .8) - ease((t - 5.) / .8))),  # leans over
    Chair(lambda t: 0.),
], ids=["walks", "gets up", "sways", "leans", "sits"])
def test_nobody_else_is_taken_for_somebody_on_a_chair(chair):
    r, rows = ride(chair, 9.)
    assert told(r) == []
    if chair.high is not walks:
        assert rows[:, 1].max() < .6


def test_loopys_own_turning_does_not_make_somebody_roll():
    """The pose of a picture is a little late, so whoever Loopy turns past seems to move."""
    def head(t):
        return 30 * math.sin(2 * math.pi * .5 * t), 0., 0.
    still = Chair(lambda t: math.tan(math.radians(.07 * 30 * math.pi * math.cos(2 * math.pi * .5 * t))))
    r, rows = ride(still, 10., head=head)
    assert told(r) == [] and rows[:, 1].max() < .3


def test_only_the_one_it_is_with_is_told_of():
    assert told(ride(Chair(glides((3., .7, 1.6))), 8., who="p2")[0]) == []


# Where they will be


def test_the_gaze_is_sent_ahead_of_the_pictures_and_hardly_past_the_end():
    chair = Chair(glides((3., .6, 1.8), (7., -.6, 2.2)))
    _, rows = ride(chair, 12.)
    now, _, sent = rows.T
    there = np.array([chair.place(t + .2)[0] for t in now])  # when the head gets there
    middle = (now > 8.) & (now < 9.)
    seen = np.array([chair.place(t - LATE)[0] for t in now])
    assert abs(sent - there)[middle].mean() < .35 * abs(seen - there)[middle].mean()
    assert sent.min() > there.min() - 7


def test_somebody_who_swings_to_and_fro_is_expected_back():
    chair = Chair(lambda t: .35 * math.sin(2 * math.pi * (t - 2) / 2.4) * float(ease((t - 2) / 1.)))
    r, rows = ride(chair, 14.)
    now, _, sent = rows.T
    there = np.array([chair.place(t + .2)[0] for t in now])
    assert abs(sent - there)[now > 9].mean() < 4  # of 19 to either side
    assert told(r)[0] == "glide" and told(r).count("fro") >= 2


def test_out_of_reach_and_back_again():
    r, _ = ride(Chair(glides((3., .5, 1.2), (5.5, 1.6, 1.6), (10., .1, 1.6))), 14.)
    assert told(r)[0] == "glide" and [x for x in told(r) if x in ("away", "back")] == ["away", "back"]


# Round and round


def spins(begin, lasts=2.4, side=-1):
    """What the eyes read of a filmed turn: the face stays with Loopy for a while, is gone, and is back before the shoulders are."""
    def turned(t):
        a = 2 * math.pi * float(np.clip((t - begin) / lasts, 0., 1.))
        yaw = (math.degrees(a - .75 * math.sin(a)) + 180) % 360 - 180
        return (side * yaw if abs(yaw) < 50 else None), math.cos(a)
    return turned


@pytest.mark.parametrize("side", [-1, 1])
def test_a_spin_is_noticed_as_it_begins_and_counted_when_they_are_round(side):
    r, _ = ride(Chair(lambda t: 0., turned=spins(3., side=side)), 7.)
    assert told(r) == ["round", "spin"]
    assert 3.3 < r.news[0].at < 3.9 and 4.4 < r.news[1].at < 5.4
    assert r.news[1].count == 1


def test_a_chair_turned_to_the_table_beside_them_is_no_spin():
    """Foreshortened shoulders while clapping should not start a spin."""
    aside = lambda t: 65 * float(ease((t - 3) / .4) - ease((t - 5) / .4))  # noqa: E731
    r, _ = ride(Chair(lambda t: 0., turned=lambda t: (-.45 * aside(t), math.cos(math.radians(aside(t))))), 8.)
    assert told(r) == []


def test_a_slow_spin_in_which_the_head_goes_first_is_whole_too():
    """Turn away, leave the shoulders visible, then occlude the face for several seconds."""
    def turned(t):
        yaw = float(np.interp(t, (3., 3.5, 3.51, 7.), (0., -41., 31., 31.)) if t < 7 else np.interp(t, (7., 7.5), (31., 0.)))
        return None if 3.5 < t < 7 else yaw, float(np.interp(t, (3.2, 3.5, 6.9, 7., 7.3), (1., .79, .1, .42, 1.)))
    r, _ = ride(Chair(lambda t: 0., turned=turned), 9.)
    assert told(r) == ["spin"]


@pytest.mark.parametrize("broad,back,told_of", [(.4, 0., ["spin"]), (1., 0., []), (.4, -45., [])])
def test_whoever_looks_at_somebody_else_has_not_come_round_and_neither_has_the_other(broad, back, told_of):
    """The face goes away over broad shoulders. Back come narrow ones, or the same broad ones, or somebody else's face from another place."""
    r = Ride()
    for now in np.arange(0., 8., 1 / FPS):
        yaw = float(np.interp(now, (3., 3.4), (0., -42.))) if now < 3.45 else 35. if now > 5. else None
        name, at = ("p1", 0.) if now < 5 else ("p7", back)
        if yaw is not None:
            r.look(name, Look(now, 0., 0., yaw, math.tan(math.radians(at)), 1., broad if now > 5 else 1.))
        r.see(now, name, {name: (now, at, -12.)}, {"p1", "p7"})
    assert told(r) == told_of


def test_a_look_over_the_shoulder_is_no_spin():
    def looks(t):
        yaw = 80 * float(ease((t - 3.) / .5) - ease((t - 4.5) / .5))
        return (yaw if yaw < 50 else None), 1. - .25 * yaw / 80
    assert told(ride(Chair(lambda t: 0., turned=looks), 7.)[0]) == []


def test_a_spin_is_whole_when_the_tracker_gives_them_a_new_name():
    r, turned = Ride(), spins(3.)
    for now in np.arange(0., 6., 1 / FPS):
        yaw, broad = turned(now)
        name = "p1" if now < 4.2 else "p7"
        if yaw is not None:
            r.look(name, Look(now, 0., 0., yaw, 0., 1., broad))
        r.see(now, name if yaw is not None else "", {name: (now, 0., -12.)}, {"p1", "p7"})
    assert told(r) == ["round", "spin"] and r.news[-1].who == "p7"


def test_a_second_spin_makes_it_dizzier_and_its_head_goes_the_way_they_went():
    r = Ride()
    for side in (1., -1.):
        rows = [r._round(side, 80., 190.), r._dizzy(1), r._dizzy(2)]
        assert np.sign(rows[0][:, YAW][np.argmax(abs(rows[0][:, YAW]) > 4)]) == side  # off to the same side as in a mirror
        assert len(rows[2]) > len(rows[1]) + 30
        for x in rows:
            assert abs(x[0]).max() < 1e-6 and abs(x[-1]).max() < 1e-3  # it begins and ends where it was
            assert abs(np.diff(x[:, ROLL])).max() / DT < 50  # a head cannot roll faster


# What it does to the body


def riding(chair, seconds, act=None, beat=lambda now: None, **options):
    robot = Robot(**options)
    mirror = robot.stream.mirror
    mirror.who, mirror.lead = chair.name, False
    robot.stream.react(0., reaction("look", about=chair.name))

    def step(now):
        chair.seen(mirror, now)
        if act:
            act(now, robot.stream)
    return robot, robot.run(seconds, step, lambda now: dict(chair.track), beat)


def test_torso_and_head_swing_after_them_as_one_with_the_ears_behind():
    chair = Chair(glides((4., .75, 1.6), (8., -.6, 2.)), far=lambda t: 1.)
    robot, rows = riding(chair, 13.)
    at = lambda t: round(t / DT)  # noqa: E731
    there = chair.place(7.)[0]
    assert rows[at(7.), YAW] == pytest.approx(there, abs=4) and rows[at(7.), BODY] == pytest.approx(there, abs=6)
    swing = rows[at(8.7):at(10.2)]
    assert abs(swing[:, YAW] - swing[:, BODY]).max() < 17  # the neck does not run ahead
    still = rows[at(3.5), [RIGHT, LEFT]]
    both = (swing[:, [RIGHT, LEFT]] - still).mean(axis=1)
    assert both.max() > 25  # to its right it goes, and the ears stream to the left
    assert swing[:, ROLL].max() > 4  # and it leans into the curve
    late = rows[at(10.2):at(11.2), YAW]
    assert late.min() < rows[-1, YAW] - 1  # a little too far, and back


def test_a_dance_turns_to_somebody_who_rolls_in_time_with_them():
    """Keep company during a seated dance."""
    chair = Chair(lambda t: .3 * math.sin(2 * math.pi * (t - 3) / 3.) * float(ease((t - 3) / 1.5)))
    robot, rows = riding(chair, 16., lambda now, stream: now == 2. and stream.react(now, reaction("groove", about="p1", intensity=1.)),
                         lambda now: Beat(math.ceil(now / .5) * .5, .5))
    assert robot.stream.status(robot.now)["skill"] == "groove"
    t = np.arange(len(rows)) * DT
    there = np.array([chair.place(x)[0] for x in t])
    torso = np.convolve(rows[:, BODY], np.ones(50) / 50, "same")  # without the dance itself, which goes to and fro once a second
    late = {d: np.corrcoef(there[400:750], torso[400 + d:750 + d])[0, 1] for d in range(0, 50, 5)}
    assert max(late, key=late.get) * DT < .5 and np.ptp(rows[400:750, PITCH]) > 8


def test_without_a_chair_the_torso_stays_where_it_is():
    """The same way walked: the gaze follows, and nothing swings."""
    walked = Chair(glides((4., .3, 1.6)), high=lambda t: HIGH + (.02 * math.sin(2 * math.pi * 1.8 * t) if 4 < t < 5.6 else 0.))
    _, rows = riding(walked, 8.)
    ears = rows[round(4.6 / DT):round(6.4 / DT), [RIGHT, LEFT]] - rows[round(4. / DT), [RIGHT, LEFT]]
    assert abs(ears.mean(axis=1)).max() < 20 and rows[-1, YAW] == pytest.approx(walked.place(8.)[0], abs=4)


@pytest.mark.parametrize("call", ["stop", "hold"])
def test_a_stop_in_the_middle_of_a_ride_ends_it_on_the_next_tick(call):
    chair, asked = Chair(lambda t: .4 * math.sin(2 * math.pi * (t - 2) / 2.4) * float(ease((t - 2) / 1.))), []

    def act(now, stream):
        if now >= 7. and abs(stream.plan.gaze[PAST, 0, 1]) > 30 and not asked:
            asked.append(now)
            getattr(stream, call)(now)
    robot, rows = riding(chair, 11., act)
    speed = abs(np.diff(rows, axis=0)) / DT
    k = round(asked[0] / DT)
    assert speed[k - 1, YAW] > 10  # it was swinging
    assert (np.diff(speed[k:k + 25, [ROLL, YAW, BODY]], axis=0) < .05).all()  # from the next tick on it only gets slower
    assert not speed[k + 40:, [ROLL, YAW, BODY]].any()


def test_a_spin_is_gone_round_with_and_leaves_it_dizzy():
    chair, sent = Chair(lambda t: 0., turned=spins(3.)), []

    def act(now, stream):
        for n in list(stream.mirror.ride.news)[len(sent):]:
            sent.append((now, n.what))
            assert stream.react(now, reaction(dict(round="wiggle", spin="recover")[n.what], about="p1", mood="playful", intensity=.8))
    robot, rows = riding(chair, 11., act)
    assert [what for _, what in sent] == ["round", "spin"]
    round_, dizzy = (rows[round(sent[0][0] / DT):round(sent[1][0] / DT)], rows[round(sent[1][0] / DT):])
    assert np.ptp(round_[:, ROLL]) > 12 and np.ptp(dizzy[:, ROLL]) > 14
    assert dizzy[:, RIGHT].min() < -70 and dizzy[:, LEFT].max() > 70  # ears apart
    assert np.ptp(dizzy[round(1.8 / DT):, YAW]) > 20  # and it shakes its head


# What is told


def test_system_2_is_told_of_a_ride_once():
    along, r, said = Along(), Ride(), []
    chair = Chair(lambda t: .35 * math.sin(2 * math.pi * (t - 2) / 2.4) * float(ease((t - 2) / 1.)) if t < 12 else 0.)
    mirror = type("Mirror", (), dict(who="p1", strength=1., led=None, ride=r, partner=None, coupling=type("C", (), dict(following=0.))))
    for now in np.arange(0., 12. + CHAIR_S / 2, .08):
        r.see(now, "p1", chair.seen(r, now), {"p1"})
        if news := along(mirror, now):
            said.append(news)
        if 6 < now < 12:
            assert along.goes_on(now)
    assert said == [("copy_head", RIDES)] and not along.goes_on(now)


def test_in_play_the_body_rides_along_and_says_so(bank, virtual):  # noqa: F811
    async def run():
        begin = time.monotonic()

        def way(at):
            x = .5 * math.sin(2 * math.pi * max(0., at - begin - 5) / 3.) * (at < begin + 17)
            return dict(bearing=math.degrees(math.atan2(x, 1.1)))

        async with visit(bank, Crowd(p1=way)) as (p, v):
            expect, notes = p.body.policy.movements.expect, []

            def heard(move, now):
                notes.append(str(move))
                return expect(move, now)

            p.body.policy.movements.expect = heard
            await asyncio.sleep(16.)
            since = time.monotonic() - 6
            t = np.array([x for x in p.robot.times if x >= since])
            them, us = np.array([way(x)["bearing"] for x in t]), p.robot.since(since)[:, 2]
            assert np.corrcoef(them[10:], us[:-10])[0, 1] > .8 and np.ptp(us) > 25  # sent so early that the head is there when they are
            assert sum(RIDES in note for note in notes) == 1

    virtual(run())
