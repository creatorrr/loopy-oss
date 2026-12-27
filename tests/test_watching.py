"""People drawn from known positions and angles, and workers that die, stall and come back."""

import contextlib
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.perception.watching import (
    FACE,
    FORGET_S,
    FRESH_S,
    HEAD_M,
    Crowd,
    View,
    Watching,
    best_engine,
    facing,
    solve,
    turned,
)
from loopy.perception.watching_worker import HEADER, JOINTS, Vision

CAMERA = Watching(command=["none"]).calibration
STILL = np.zeros(9)


def head(roll=0., pitch=0., yaw=0.):
    """Turns a face about its own axes, then nods it, then turns it about the upright: right, down, toward the camera."""
    r, p, y = np.radians([roll, pitch, yaw])
    return (np.array([[math.cos(y), 0, -math.sin(y)], [0, 1, 0], [math.sin(y), 0, math.cos(y)]])
            @ np.array([[1, 0, 0], [0, math.cos(p), math.sin(p)], [0, -math.sin(p), math.cos(p)]])
            @ np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]]))


def seen_from(pose, points):
    """Room points, from where the camera is when Loopy faces forward, as shares of the picture."""
    mount, turn = CAMERA.T_head_cam, turned(*pose[:3])
    eye = turn @ mount[:3, 3] + pose[6:9] - mount[:3, 3]
    x, y, z = ((points - eye) @ (turn @ mount[:3, :3])).T
    view = View(CAMERA, pose)
    return np.column_stack((x / z, y / z)) * view.focal + view.middle


def person(pose=STILL, bearing=0., elevation=10., distance=1., angles=(0, 0, 0), hand=None, marks=True, lips=0., chin=None, bob=0.):
    """One face as the worker reports it, and the body below it. ``hand`` is right and down of the head in metres.

    A face is a hand's breadth before the neck that it nods about, so it falls with the chin. ``chin`` is how many degrees that
    is down when the landmarks tell something else, and ``bob`` lowers the whole person by so many metres.
    """
    b, e = math.radians(bearing), math.radians(elevation)
    middle = distance * np.array([math.cos(e) * math.cos(b), math.cos(e) * math.sin(b), math.sin(e)])
    right, down, away = facing(middle)

    def put(x):
        return seen_from(pose, middle + (np.asarray(x, float) + (0, bob, 0)) @ np.array([right, down, -away]))

    fall = 0, .1 * math.sin(math.radians(angles[1] if chin is None else chin)), 0
    mouth = [(-.025, .07, 0), (.025, .07, 0), (0, .06, .01), (0, .08 + lips, .01), (0, .069, .01), (0, .071 + lips, .01)]
    face, mouth = put(FACE @ head(*angles).T + fall), put(np.add(mouth, fall))
    (x0, y0), (x1, y1) = face.min(0), face.max(0)
    body = np.zeros((len(JOINTS), 3))
    body[:5, :2], body[:5, 2] = put([(0, .038, 0), (-.075, .01, -.09), (.075, .01, -.09), (-.18, .3, -.1), (.18, .3, -.1)]), .9
    hands = []
    if hand is not None:
        x, y = hand
        body[7, :2], body[7, 2] = put([(x, y + .08, 0)])[0], .9
        hands = [[*put([(x, y, 0)])[0], .9, *put([(x * 1.02, y - .08, 0)])[0]]]
    face = [x0, y0, x1, y1 + (y1 - y0) * .5, .9, face.tolist() if marks else None, mouth.tolist()]
    return dict(faces=[face], bodies=[body.tolist()], hands=hands)


def together(*answers):
    return {key: [row for answer in answers for row in answer[key]] for key in ("faces", "bodies", "hands")}


def watch(moment, seconds, crowd=None, hz=15, begin=0.):
    """Feed ``moment(t)``, which gives an answer or an answer and a pose. Returns the crowd and who was seen each time."""
    crowd, rows = crowd or Crowd(CAMERA), []
    for t in begin + np.arange(0, seconds, 1 / hz):
        answer = moment(t)
        answer, pose = answer if isinstance(answer, tuple) else (answer, STILL)
        rows.append(crowd.see(float(t), pose, answer))
    return crowd, rows


@pytest.mark.parametrize("angles", [(0, 0, 0), (25, 0, 0), (-30, 10, 0), (0, 0, 30), (10, -20, -25), (0, 25, 10)])
@pytest.mark.parametrize("distance", [.4, 1., 2.5])
def test_a_face_gives_back_the_angles_and_distance_it_was_drawn_with(angles, distance):
    at = FACE @ head(*angles).T
    turn, _, far, misfit = solve(at[:, :2] / (distance - at[:, 2])[:, None])
    assert np.allclose(turn, head(*angles), atol=.01)
    assert far == pytest.approx(distance, rel=.01) and misfit < 1e-3


def test_a_person_has_a_place_in_the_room_and_signs_as_in_a_mirror():
    crowd, _ = watch(lambda t: person(bearing=20, elevation=12, distance=1.2), 2)
    _, rows = watch(lambda t: person(bearing=20, elevation=12, distance=1.2, angles=(20, 0, 25)), 1, crowd, begin=2.)
    (one,) = rows[-1]
    assert one.bearing == pytest.approx(20, abs=2) and one.elevation == pytest.approx(12, abs=2)
    assert one.distance == pytest.approx(1.2, abs=.08) and one.side == pytest.approx(1.2 * math.sin(math.radians(20)), abs=.06)
    assert one.roll == pytest.approx(20, abs=2) and one.yaw == pytest.approx(25, abs=3) and abs(one.pitch) < 3
    assert one.facing and one.whole and one.known["angles"].sure > .6 and one.known["angles"].at == one.seen_at
    x0, y0, x1, y1 = one.head
    assert (y1 - y0) * CAMERA.height / CAMERA.K[1, 1] * one.distance == pytest.approx(HEAD_M, rel=.05)
    crowd, _ = watch(lambda t: person(), 2)
    _, rows = watch(lambda t: person(angles=(0, 15, 0)), .5, crowd, begin=2.)
    assert rows[-1][0].pitch > 12  # chin down is positive


def test_loopys_own_tilt_and_nod_do_not_pass_for_somebody_moving():
    def moment(t):
        pose = STILL.copy()
        pose[:3] = 15 * math.sin(2 * t), 8 * math.sin(3 * t), 12 * math.sin(t)
        return person(pose, bearing=5, elevation=2), pose

    crowd, rows = watch(moment, 6)
    looks = np.array([row[0].look for row in rows[8:]])
    assert np.ptp(looks[:, 1]) < 2 and np.ptp(looks[:, 4]) < .02
    assert abs(np.array([row[0].roll for row in rows[8:]])).max() < 2
    assert not crowd.events()


def test_everything_is_less_sure_while_the_head_turns_fast():
    slow, _ = watch(lambda t: person(), 1)
    fast, rows = watch(lambda t: (person(pose := np.array([0, 0, 150 * t - 40, 0, 0, 0, 0, 0, 0.]), bearing=0), pose), .5)
    assert rows[-1][0].known["angles"].sure < .4 * slow.people()[0].known["angles"].sure


def test_a_held_tilt_stays_a_tilt_and_a_small_lasting_lean_becomes_usual():
    crowd, _ = watch(lambda t: person(), 3)
    _, rows = watch(lambda t: person(angles=(18, 0, 0)), 8, crowd, begin=3.)
    assert rows[-1][0].roll > 13
    _, rows = watch(lambda t: person(angles=(3, 0, 0)), 20, begin=0.)
    assert abs(rows[-1][0].roll) < .5


def wobble(size, hz, axis, t, begin=2., times=3):
    angles = np.zeros(3)
    if begin <= t < begin + times / hz:
        swing = 2 * math.pi * hz * (t - begin)
        angles[axis] = size * (1 - math.cos(swing)) / 2 if axis == 1 else size * math.sin(swing)
    return angles


@pytest.mark.parametrize("hz, times", [(1., 1), (1.2, 2), (1.8, 3)])
def test_nods_are_counted(hz, times):
    crowd, _ = watch(lambda t: person(angles=wobble(15, hz, 1, t, times=times)), 6)
    (event,) = crowd.events()
    assert (event.kind, event.count) == ("nod", times)
    assert event.at == pytest.approx(2, abs=.25) and event.until == pytest.approx(2 + times / hz, abs=.3)
    assert event.noticed < 2 + 1.6 / hz


def blurry(rng, angles, much, **more):
    """Somebody whose landmarks are a little wrong in every picture, and show so little of a nod that four fifths of it are read."""
    return person(angles=np.multiply(angles, (1, .65, 1)) + rng.normal(0, much, 3) * (.4, 1, .9), chin=angles[1], **more)


@pytest.mark.parametrize("size, hz", [(8., 1.2), (9., 1.5), (10., 1.)])
def test_one_small_nod_is_read(size, hz):
    for seed in range(5):
        rng = np.random.default_rng(seed)
        crowd, _ = watch(lambda t, rng=rng: blurry(rng, wobble(size, hz, 1, t, times=1), .5), 5)
        (event,) = crowd.events()
        assert (event.kind, event.count) == ("nod", 1) and event.at == pytest.approx(2, abs=.3)


@pytest.mark.parametrize("shoulders", [True, False])
def test_nods_are_read_while_loopy_nods_as_well_and_none_are_made_up(shoulders):
    """Where its head was is known 15 ms wrong, which moves a face in the room by as much as a nod does."""
    found = 0
    for seed in range(8):
        rng = np.random.default_rng(seed)

        def moment(t, rng=rng):
            was, told = STILL.copy(), STILL.copy()
            for pose, at in ((was, t), (told, t + .015)):
                pose[:3] = 4 * math.sin(2 * at), 6 * math.sin(5 * at + 1), 5 * math.sin(1.3 * at)
            seen = blurry(rng, wobble(12, 1.2, 1, t, begin=6., times=2), 1.2, pose=was, elevation=2.)
            return seen if shoulders else seen | dict(bodies=[]), told

        nods = [e for e in watch(moment, 12)[0].events() if e.kind == "nod"]
        found += any(5.5 < e.at < 7.5 for e in nods)
        assert all(5.5 < e.at < 7.5 for e in nods)
    assert found == 8


def test_a_nod_is_a_chin_and_a_face_that_go_down_together():
    assert watch(lambda t: person(angles=wobble(15, 1.2, 1, t)), 6)[0].events()
    assert not watch(lambda t: person(angles=wobble(15, 1.2, 1, t), chin=0.), 6)[0].events()  # landmarks that guess what a mug hides
    assert not watch(lambda t: person(bob=.0015 * wobble(15, 1.2, 1, t)[1]), 6)[0].events()  # somebody who bounces on a chair
    assert not watch(lambda t: person(bob=.0015 * wobble(15, 1.2, 1, t)[1]) | dict(bodies=[]), 6)[0].events()
    assert not watch(lambda t: person(angles=wobble(4, 1.2, 1, t), chin=0., bob=.002 * wobble(15, 1.2, 1, t)[1]) | dict(bodies=[]), 6)[0].events()


@pytest.mark.parametrize("to_and_fro, chin, turn, shoulders", [(.05, 2., 0., True), (.03, 2., 0., False), (0., 2., 20., True)])
def test_a_chair_that_rolls_or_turns_makes_no_nod_of_a_chin_that_hardly_moves(to_and_fro, chin, turn, shoulders):
    """The eyes are a hand and a half above Loopy's, so they look higher from near by, and shoulders that turn look narrower."""
    up = STILL.copy()
    up[1] = -15.

    def moment(t):
        way = math.sin(2 * math.pi * t) * min(1., t / 2)
        near, narrow = to_and_fro * way, math.cos(math.radians(turn * math.sqrt(max(0., (1 + way) / 2))))
        away = math.hypot(.8 - near, .28)
        seen = person(up, elevation=math.degrees(math.asin(.28 / away)), distance=away, angles=(0, -chin * way, 0))
        body = np.array(seen["bodies"][0])
        body[3:5, 0] = body[3:5, 0].mean() + narrow * (body[3:5, 0] - body[3:5, 0].mean())
        return seen | dict(bodies=[body.tolist()] if shoulders else []), up

    assert not watch(moment, 8)[0].events()


def test_an_event_is_new_when_it_can_be_told_and_not_when_it_was_filmed():
    crowd = Crowd(CAMERA)
    for t in np.arange(0, 4, 1 / 15):
        crowd.see(float(t), STILL, person(angles=wobble(15, 1., 1, t, times=1)), now=float(t) + .45)
    (event,) = crowd.events()
    assert event.at == pytest.approx(2, abs=.25) and event.noticed == pytest.approx(3.3, abs=.25)


def test_shakes_are_counted_and_are_not_nods():
    crowd, _ = watch(lambda t: person(angles=wobble(14, 1.2, 2, t)), 6)
    (event,) = crowd.events()
    assert event.kind == "shake" and event.count == 3


def test_talking_and_looking_about_are_neither():
    rng = np.random.default_rng(3)
    path = np.cumsum(rng.normal(0, 1.2, (900, 3)), 0)
    path -= np.array([np.convolve(np.pad(x, 15, "edge"), np.ones(31) / 31, "valid") for x in path.T]).T  # wandering, never far

    def moment(t):
        look_aside = 35 if 20 < t < 22 else 0
        look_down = 25 if 30 < t < 33 else 0
        return person(angles=path[int(t * 15)] + (0, look_down, look_aside), lips=.01 * abs(math.sin(9 * t)))

    crowd, rows = watch(moment, 50)
    assert not crowd.events()
    assert rows[-1][0].mouth > 1
    _, rows = watch(lambda t: person(), 3)
    assert rows[-1][0].mouth < .5


def test_a_wave_needs_a_raised_hand_that_goes_back_and_forth():
    def waving(height):
        return lambda t: person(hand=(-.3 + .07 * math.sin(2 * math.pi * 1.5 * t), height))

    (event,) = watch(waving(.05), 3)[0].events()
    assert event.kind == "wave" and event.count >= 3
    assert not watch(waving(.4), 3)[0].events()
    assert not watch(lambda t: person(hand=(-.3, .05)), 3)[0].events()
    right, left = watch(waving(.05), 1)[1][-1][0].hands
    assert left is None and right[0] < right[2] < .5  # the person's right hand is on the left of the picture


@pytest.mark.parametrize("hand", [(-.15, -.2), (-.28, -.05)])
@pytest.mark.parametrize("size", [8., 14.])
def test_loopys_own_tilt_makes_no_wave_of_a_raised_hand_and_hides_none(hand, size):
    def moment(moves):
        def at(t):
            pose = STILL.copy()
            pose[0] = size * math.sin(2 * math.pi * .85 * t)
            x = hand[0] + moves * .06 * math.sin(2 * math.pi * 1.5 * t)
            return person(pose * (1.1, *[1] * 8), elevation=0., hand=(x, hand[1])), pose  # it tilts a tenth more than it says
        return at

    crowd, seen = watch(moment(False), 4, Crowd(CAMERA, 1.1))
    palms = np.array([palm for people in seen for p in people for palm in p.palms if palm])
    assert not crowd.events() and len(palms) > 40 and np.ptp(palms, axis=0).max() < .12  # the hand stays beside the head
    (event,) = watch(moment(True), 4, Crowd(CAMERA, 1.1))[0].events()
    assert event.kind == "wave" and event.count >= 4


def test_a_camera_on_the_desk_does_not_turn_with_loopys_head():
    for fixed, bearing in ((True, 0.), (False, 20.)):
        watching = Watching(command=["none"], fixed=fixed)
        watching._ask = lambda *_: person(elevation=0.)
        watching.offer_frame(FRAME, received_at=time.monotonic(), pose=(0, 0, 20., *[0] * 6))
        watching._look()
        (one,) = watching.people()
        assert one.bearing == pytest.approx(bearing, abs=1)


def test_somebody_who_dances_has_more_energy_than_somebody_who_sits():
    _, still = watch(lambda t: person(), 3)
    _, dancing = watch(lambda t: person(bearing=8 * math.sin(6 * t), angles=(12 * math.sin(6 * t), 0, 0), hand=(-.3, .2 * math.sin(6 * t))), 3)
    assert still[-1][0].energy < .1 and dancing[-1][0].energy > .5


def test_two_people_keep_their_names_whatever_order_they_come_in():
    def moment(t):
        two = [person(bearing=-18 + 4 * t, distance=.8), person(bearing=18, distance=1.6)]
        return together(*(two if int(t * 15) % 2 else two[::-1]))

    _, rows = watch(moment, 4)
    assert all([p.id for p in row] == [p.id for p in rows[0]] and row[0].distance < row[1].distance for row in rows)
    assert len({p.id for p in rows[0]}) == 2


@pytest.mark.parametrize("both", [True, False])
@pytest.mark.parametrize("seconds", [1., 2.])
def test_people_who_cross_keep_their_names(both, seconds):
    def moment(t):
        across = 44 * min(1., max(0., (t - 1) / seconds)) - 22
        aside = -across if both else 0.
        near, far = person(bearing=across, distance=1.), person(bearing=aside, distance=1.15)
        return near if abs(across - aside) < 9 else together(near, far)  # the nearer one hides the other

    _, rows = watch(moment, seconds + 2)
    first, last = ({p.bearing > 0 if both or abs(p.bearing) > 5 else None: p.id for p in row} for row in (rows[0], rows[-1]))
    assert len(first) == len(last) == 2 and first[False] == last[True]
    assert len({p.id for row in rows for p in row}) == 2


def test_eyes_above_the_picture_are_not_a_head_thrown_back():
    whole = person(elevation=20.)
    squeezed = person(elevation=22.5, distance=1.5, angles=(6, -25, 10))  # what the engine makes of nose, mouth and chin
    assert squeezed["faces"][0][1] < .05
    crowd, rows = watch(lambda t: whole, 2)
    before = rows[-1][0]
    _, rows = watch(lambda t: squeezed, 1, crowd, begin=2.)
    assert {p.id for row in rows for p in row} == {before.id} and all(row[0].look is None for row in rows)
    assert abs(rows[2][0].pitch - before.pitch) < 1 and rows[-1][0].roll is None
    assert rows[-1][0].distance == pytest.approx(before.distance, rel=.02) and rows[-1][0].elevation > before.elevation and not rows[-1][0].whole
    _, rows = watch(lambda t: whole, .3, crowd, begin=3.)
    assert rows[-1][0].look is not None and not crowd.events()


def test_a_short_absence_keeps_the_name_and_a_long_one_does_not():
    crowd, rows = watch(lambda t: person(), 1)
    name = rows[-1][0].id
    nobody = dict(faces=[], bodies=[], hands=[])
    watch(lambda t: nobody, 2, crowd, begin=1.)
    assert watch(lambda t: person(), .5, crowd, begin=3.)[1][-1][0].id == name
    watch(lambda t: nobody, FORGET_S + 1, crowd, begin=3.5)
    assert watch(lambda t: person(), .5, crowd, begin=10.)[1][-1][0].id != name


def test_what_cannot_be_told_is_missing_and_not_zero():
    crowd, _ = watch(lambda t: person(), 1)
    hidden = person(marks=False)
    first, *_, last = watch(lambda t: hidden, 1, crowd, begin=1.)[1]
    assert first[0].roll is not None and first[0].look is None and first[0].known["angles"].at < 1.  # old, and says so
    assert last[0].roll is None and last[0].mouth is None and "angles" not in last[0].known and not last[0].facing
    turned_away = dict(hidden, faces=[])
    _, rows = watch(lambda t: turned_away, .5)
    assert rows[-1][0].roll is None and rows[-1][0].bearing == pytest.approx(0, abs=3) and rows[-1][0].distance == pytest.approx(1, rel=.2)


def test_shoulders_that_turn_with_a_chair_look_narrow_and_those_at_the_edge_of_the_picture_say_nothing():
    def turned_by(degrees, **where):
        answer = person(**where)
        body = answer["bodies"][0]
        middle, half = (body[3][0] + body[4][0]) / 2, (body[4][0] - body[3][0]) / 2 * math.cos(math.radians(degrees))
        body[3][0], body[4][0] = middle - half, middle + half
        return answer

    crowd, rows = watch(lambda t: turned_by(0, distance=1.1), 2)
    assert rows[-1][0].broad == pytest.approx(1, abs=.03) and rows[-1][0].look[-1] == rows[-1][0].broad
    crowd, rows = watch(lambda t: turned_by(0, distance=.8), 1, crowd, begin=2.)  # nearer they look broader, and are not
    assert rows[-1][0].broad == pytest.approx(1, abs=.05)
    for begin, degrees in ((3., 60), (3.3, 90), (3.6, 120)):
        _, rows = watch(lambda t, d=degrees: turned_by(d, distance=.8), .2, crowd, begin=begin)
        assert rows[-1][0].broad == pytest.approx(math.cos(math.radians(degrees)), abs=.06)
    _, rows = watch(lambda t: turned_by(0, bearing=29., distance=.8), .5, crowd, begin=4.)
    assert rows[-1][0].broad is None and rows[-1][0].look is not None and math.isnan(rows[-1][0].look[-1])


def test_a_face_turned_far_aside_is_seen_and_not_mirrored():
    crowd, _ = watch(lambda t: person(), 1)
    _, rows = watch(lambda t: person(angles=(0, 0, 25)), .5, crowd, begin=1.)
    assert rows[-1][0].look is not None
    _, rows = watch(lambda t: person(angles=(0, 0, 50)), .5, crowd, begin=1.5)
    assert rows[-1][0].look is None and rows[-1][0].yaw > 25 and rows[-1][0].seen_at > 1.9


def test_somebody_bent_over_a_telephone_is_not_facing_loopy():
    for elevation in (5., 18.):  # looking down at Loopy from high up is no telephone
        _, rows = watch(lambda t, up=elevation: person(elevation=up, angles=(0, up - 5, 0)), 1)
        assert rows[-1][0].facing
        _, rows = watch(lambda t, up=elevation: person(elevation=up, angles=(0, up + 14, 0)), 1)
        assert not rows[-1][0].facing and rows[-1][0].look is not None


def test_a_face_cut_by_the_edge_has_no_side_to_mirror():
    _, rows = watch(lambda t: person(elevation=22.), 1)
    assert not rows[-1][0].whole and math.isnan(rows[-1][0].look[4]) and rows[-1][0].roll == pytest.approx(0, abs=1)


# The worker process ---------------------------------------------------------------------------------

WORKER = f"""
import json, sys, time
def say(x): print(json.dumps(x), flush=True)
say(dict(ready="fake"))
for k in range(10**6):
    w, h = __import__("struct").unpack("{HEADER.format}", sys.stdin.buffer.read({HEADER.size}))
    sys.stdin.buffer.read(w * h * 3)
    if k == {{last}}: {{end}}
    say(json.loads({{answer!r}}))
"""


def fake(end="pass", last=-1):
    return [sys.executable, "-c", WORKER.format(answer=json.dumps(person()), last=last, end=end)]


FRAME = np.zeros((720, 1280, 3), np.uint8)
FRAME.flags.writeable = False


def feed(watching, seconds, until=lambda: False):
    end = time.monotonic() + seconds
    while time.monotonic() < end and not until():
        began = time.monotonic()
        watching.offer_frame(FRAME, received_at=began, pose=STILL)
        assert time.monotonic() - began < .1  # the camera reader never waits
        time.sleep(1 / 30)
    return until()


@pytest.fixture
def start():
    running = []

    def begin(command):
        running.append(Watching(command=command))
        running[-1].start()
        return running[-1]

    yield begin
    for watching in running:
        watching.close()
        assert watching.process is None


def test_frames_become_people_and_people_expire(start):
    watching = start(fake())
    assert feed(watching, 10, lambda: watching.frames > 10)
    (one,) = watching.people()
    assert one.roll == pytest.approx(0, abs=1) and watching.status()["engine"] == "fake"
    assert watching.people(time.monotonic() + FRESH_S) == ()


def test_late_pictures_are_fresh_when_they_arrive_and_keep_the_time_they_were_taken(start):
    watching = start(fake())
    end = time.monotonic() + 10
    while time.monotonic() < end and watching.frames < 5:
        received = time.monotonic()
        watching.offer_frame(FRAME, received_at=received, pose=STILL, taken_at=received - .45)
        time.sleep(.05)
    (one,) = watching.people()
    assert .4 < time.monotonic() - one.seen_at < .8


def test_a_fast_camera_does_not_double_the_work():
    watching = Watching(command=["none"])
    taken = []
    for k in range(60):
        watching.offer_frame(FRAME, received_at=k / 30)
        taken.append(watching.offered[1])
    assert 29 <= len(set(taken)) <= 31


@pytest.mark.parametrize("read", [1, 2])
def test_a_picture_that_arrives_while_another_is_taken_is_looked_at_next(read):
    """The camera offers from its own thread, here just after the ``read``-th time the watching thread looks for one."""
    class Racing(Watching):
        reads, latest = -99, None

        @property
        def offered(self):
            latest, self.reads = self.latest, self.reads + 1
            if self.reads == read:
                self.offer_frame(FRAME, received_at=11.)
            return latest

        @offered.setter
        def offered(self, value):
            self.latest = value

    watching = Racing(command=["none"])
    watching._ask = lambda *_: person()
    watching.offer_frame(FRAME, received_at=10.)
    watching.reads = 0
    watching._look()
    watching._look()
    assert watching.picture[1] == watching.taken  # the newest one that was offered


def test_a_picture_shown_again_is_no_second_sighting():
    watching = Watching(command=["none"], clock=lambda: 20.)
    watching._ask = lambda *_: person()
    for received, taken, number, seen in ((1., .6, 7, 1), (1.1, .6, 8, 1), (1.2, .5, 9, 1), (1.3, .9, 7, 1), (1.4, 1., 10, 2), (1.5, 1.1, 1, 3)):
        watching.offer_frame(FRAME, received_at=received, taken_at=taken, sequence=number)
        watching._look()
        assert watching.picture[0] == seen, received  # the same exposure, an older one, the same number, and a camera that counts anew


def test_after_a_wake_nothing_from_before_is_told():
    watching = Watching(command=["none"], clock=lambda: 20.)
    watching._ask = lambda *_: person()
    watching.offer_frame(FRAME, received_at=10.)
    watching._look()
    assert watching.picture[0] == 1 and [p.id for p in watching.people(10.)] == ["p1"]
    watching.crowd.told = (SimpleNamespace(noticed=10.),)

    def slowly(*_):
        watching.forget(12.)  # it wakes while the worker still looks at a picture
        return person()

    watching._ask = slowly
    watching.offer_frame(FRAME, received_at=11.)
    watching._look()
    assert watching.picture[0] == 0 and watching.people(11.) == () and watching.events(0.) == ()
    watching._ask = lambda *_: person()
    watching.offer_frame(FRAME, received_at=12.2, taken_at=11.8)  # it has only just arrived
    watching._look()
    assert watching.picture[0] == 0
    watching.offer_frame(FRAME, received_at=12.5, taken_at=12.1)
    watching._look()
    assert watching.picture[:2] == (3, 12.1) and [p.id for p in watching.people(12.5)] == ["p2"]


def test_a_new_worker_has_seen_nobody_until_it_has_looked(start):
    watching = start(fake("sys.exit(1)", last=5))
    assert feed(watching, 10, lambda: watching.picture[0] > 0)
    watching.crowd.told = (SimpleNamespace(noticed=time.monotonic()),)
    assert feed(watching, 10, lambda: watching.failures == 1)
    deadline = time.monotonic() + 10
    while watching.fault and time.monotonic() < deadline:  # and no picture is offered meanwhile
        time.sleep(.01)
    assert watching.fault is None and watching.picture[0] == 0 and watching.events(0.) == ()
    before = watching.frames
    assert feed(watching, 10, lambda: watching.picture[0] > before)


@pytest.mark.parametrize("end", ["sys.exit(1)", "time.sleep(60)", "say('nonsense')", "sys.stdout.write('{') or sys.stdout.flush() or time.sleep(60)"])
def test_a_worker_that_dies_or_stalls_leaves_nobody_seen_and_is_replaced(start, end):
    watching = start(fake(end, last=5))
    assert feed(watching, 10, lambda: watching.failures == 1)
    time.sleep(FRESH_S)
    assert watching.people() == () and watching.fault
    assert feed(watching, 10, lambda: bool(watching.people())) and watching.fault is None


def test_a_missing_engine_is_nobody_seen(start):
    watching = start(["/no/such/python"])
    feed(watching, .3)
    assert watching.people() == () and watching.events(0) == () and "FileNotFound" in watching.status()["fault"]


def test_the_engine_of_this_machine_answers_for_an_empty_picture(start):
    command = best_engine()
    if not Path(command[0]).exists():
        pytest.skip("requires Apple Vision or the REACHY_FACE_PYTHON MediaPipe environment")
    watching = start(command)
    if not feed(watching, 30, lambda: watching.frames > 2 or watching.failures):
        pytest.fail("the engine never answered")
    if watching.failures:
        pytest.skip(f"the engine cannot run here: {watching.fault}")
    assert watching.people() == ()


@pytest.mark.parametrize("shape", [(720, 1280), (360, 640)])  # the robot's pictures, and the simulated room's
def test_apple_vision_looks_for_landmarks_in_the_picture_itself(shape):
    class Buffer(bytearray):
        def as_buffer(self, size):
            return memoryview(self)[:size]

    class Request:
        found = ()
        alloc = classmethod(lambda cls: cls())
        init = lambda self: self  # noqa: E731
        results = lambda self: self.found  # noqa: E731
        setMaximumHandCount_ = setInputFaceObservations_ = lambda self, _: None  # noqa: E731

    class Face(Request):
        found = ("a face",)

    class Landmarks(Request):
        pass

    looked = {}
    engine = Vision.__new__(Vision)
    engine.pool, engine.buffers = contextlib.nullcontext, {}
    engine.cv = SimpleNamespace(
        kCVPixelFormatType_32BGRA=0, kCVPixelBufferIOSurfacePropertiesKey=0, CVPixelBufferCreate=lambda _, w, h, *rest: (0, Buffer(w * h * 4)),
        CVPixelBufferLockBaseAddress=lambda *_: None, CVPixelBufferUnlockBaseAddress=lambda *_: None, CVPixelBufferGetBaseAddress=lambda b: b,
        CVPixelBufferGetBytesPerRow=lambda b: 4 * (1280 if len(b) > 1 << 20 else 640))
    engine.vn = SimpleNamespace(VNDetectFaceRectanglesRequest=Face, VNDetectHumanBodyPoseRequest=Request, VNDetectHumanHandPoseRequest=Request,
                                VNDetectFaceLandmarksRequest=Landmarks)
    engine._face = lambda found: found
    engine._perform = lambda buffer, *requests: looked.update({type(r): buffer[0] for r in requests})
    for shade in (42, 43):
        engine.look(np.full((*shape, 3), shade, np.uint8))
        assert looked[Landmarks] == looked[Face] == shade and len(engine.buffers) == 2
