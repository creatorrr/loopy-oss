"""What there is to look at in the room, found in painted pictures. No camera, no real room and nobody in it."""

import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from loopy.perception.curios import KNOWN, LASTS, Curios, cell
from loopy.perception.fusion import MEASURED_FOCAL_720P, Calibration
from loopy.perception.watching import View, Watching

CAMERA = Calibration([[MEASURED_FOCAL_720P[0], 0, 640], [0, MEASURED_FOCAL_720P[1], 360], [0, 0, 1]], None, 1280, 720)
ORANGE, BLUE, GREEN = (40, 130, 230), (180, 80, 30), (70, 150, 60)  # blue, green and red, as a camera has it
THINGS = {(25., -10.): ORANGE, (-22., 5.): BLUE, (2., -14.): GREEN}


def head(yaw=0., pitch=0.):
    return (0., pitch, yaw, 0., 0., 0., 0., 0., 0.)


def picture(pose, things=THINGS, light=1., person=None):
    """A grey room with round patches of colour, as the head sees it from there."""
    view, frame = View(CAMERA, pose), np.full((720, 1280, 3), 150, np.uint8)
    frame[::, ::] += np.random.default_rng(0).integers(0, 6, (720, 1280, 1), np.uint8)
    for (bearing, elevation), colour in things.items():
        b, e = math.radians(bearing), math.radians(elevation)
        ray = np.array([math.cos(e) * math.cos(b), math.cos(e) * math.sin(b), math.sin(e)])
        if (view.turn.T @ ray)[2] > .2:
            u, v = view.place(ray)
            cv2.circle(frame, (int(u * 1280), int(v * 720)), 45, colour, -1)
    if person is not None:
        u = view.place(np.array([math.cos(math.radians(person.bearing)), math.sin(math.radians(person.bearing)), math.sin(math.radians(person.elevation))]))
        x, y = int(u[0] * 1280), int(u[1] * 720)
        cv2.rectangle(frame, (x - 300, y + 90), (x + 300, 720), (60, 40, 200), -1)  # a red jumper with its arms on the table
        cv2.circle(frame, (x, y), 100, (130, 160, 210), -1)
    return np.clip(frame * light, 0, 255).astype(np.uint8)


def look(curios, at, pose, seconds=5., people=(), **how):
    """Loopy keeps its head there and the camera takes ten pictures a second. Returns the time after it."""
    frame = picture(pose, **how)
    for k in range(round(seconds * 10)):
        curios.see(at + k / 10, frame, pose, people)
    return at + seconds


def near(curios, bearing, elevation, within=3.5):
    return [s for s in curios.spots if math.hypot(s.bearing - bearing, s.elevation - elevation) < within]


def test_a_thing_is_one_spot_at_its_place_from_wherever_it_is_seen():
    curios, t = Curios(CAMERA), 0.
    for pose in (head(), head(20.), head(-20., 5.), head(4., -8.), head()):
        t = look(curios, t, pose)
    for (bearing, elevation), name in zip(THINGS, ("orange", "blue", "green"), strict=True):
        found = near(curios, bearing, elevation)
        assert len(found) == 1 and name in found[0].colour and found[0].pull > .3
    assert len(curios.spots) <= 5 and all(s.news == -math.inf for s in curios.spots) and curios.fault is None


def test_what_has_been_moved_is_news_and_an_arm_that_passes_is_not():
    curios = Curios(CAMERA)
    t = look(curios, 0., head(), 8.)
    arm = THINGS | {(-6., -4.): (130, 160, 210)}
    t = look(curios, t, head(), .9, things=arm)
    t = look(curios, t, head(), 4.)
    assert not [s for s in curios.spots if s.news > 0]
    moved = {(25., -10.): ORANGE, (-5., 5.): BLUE, (2., -14.): GREEN}
    after = look(curios, t, head(), 6., things=moved)
    news = [s for s in curios.spots if s.news > t]
    assert [s for s in news if abs(s.bearing + 5.) < 4 and "blue" in s.colour] and all(abs(s.bearing - 25.) > 5 for s in news)
    assert news[0].news - t > .8 * (LASTS - 1)
    assert not near(curios, -22., 5.) or near(curios, -22., 5.)[0].news > t  # the place it has left
    assert look(curios, after, head(), 6., things=moved) and not [s for s in curios.spots if s.news > after]  # told once


def test_it_is_noticed_as_well_when_loopy_looked_elsewhere_meanwhile():
    curios = Curios(CAMERA)
    t = look(curios, 0., head(), 8.)
    t = look(curios, t, head(36.), 5.)
    moved = {(25., -10.): ORANGE, (-10., 5.): BLUE, (2., -14.): GREEN}
    look(curios, t, head(1.), 5., things=moved)
    assert [s for s in curios.spots if s.news > t and abs(s.bearing + 10.) < 4]


def test_what_is_near_looks_displaced_when_the_head_leans_and_that_is_no_news():
    """In a gym room in which nothing ever moved it found 54 pieces of news in a quarter of an hour, and went to look at each."""
    curios, t = Curios(CAMERA), 0.
    leaning = {(bearing + aside, elevation + up): colour for ((bearing, elevation), colour), aside, up in zip(THINGS.items(), (2.4, 1.6, -2.4), (-1.6, 2.4, 1.6), strict=True)}
    for k in range(8):
        t = look(curios, t, head(), 5., things=leaning if k % 2 else THINGS)
    assert not [s for s in curios.spots if s.news > 0] and len(curios.spots) == 3


def test_news_is_told_once_however_the_head_is_turned_afterwards():
    curios = Curios(CAMERA)
    t = look(curios, look(curios, 0., head(), 6.), head(14.), 6.)
    moved, told = THINGS | {(8., 6.): (40, 40, 220)}, set()
    for pose in (head(), head(14.), head(), head(14.)):
        t = look(curios, t, pose, 6., things=moved)
        told |= {s.news for s in curios.spots if s.news > 0}
    assert len(told) == 1 and near(curios, 8., 6.)


@pytest.mark.parametrize("light", (.55, 1.4))
def test_the_light_that_changes_is_no_news(light):
    curios = Curios(CAMERA)
    t = look(curios, 0., head(), 8.)
    bright = curios.light
    look(curios, t, head(), 6., light=light)
    assert not [s for s in curios.spots if s.news > 0] and (curios.light > bright) == (light > 1)


def test_nobody_is_kept_and_nobody_is_a_thing():
    somebody = SimpleNamespace(id="p1", bearing=8., elevation=8., distance=.7, seen_at=0.)
    curios, t = Curios(CAMERA), 0.
    for pose in (head(), head(15.), head(-10.)):  # their face leaves the picture and their arms do not
        for _ in range(8):
            somebody.seen_at = t if pose[2] == 0 else somebody.seen_at
            t = look(curios, t, pose, .8, [somebody] if pose[2] == 0 else [], person=somebody, things={(-36., 0.): BLUE})
    row, column = (round(v) for v in cell(8., 6.))
    assert curios.looks[row, column] == 0 and curios.looks.sum() > 5000
    blue, _, red = np.moveaxis(curios.map, -1, 0)
    assert (red - blue).max() < .05  # neither the jumper nor a face
    assert ["blue" in s.colour for s in curios.spots] == [True]


def test_a_head_that_turns_sees_nothing_and_a_fault_is_not_the_eyes_fault(caplog):
    curios = Curios(CAMERA)
    for k in range(40):
        assert not curios.see(k / 10, picture(head()), head(k * 1.))
    assert not curios.spots and curios.light is None
    assert curios.see(10., picture(head()), head()) is False and curios.see(10.1, None, head()) is True  # no picture, and nobody is told off
    assert curios.fault and curios.spots == () and not curios.see(20., picture(head()), head())


def test_whoever_knows_better_what_stands_out_is_believed():
    curios, t, frame = Curios(CAMERA), 0., picture(head(), {})
    x, y = View(CAMERA, head()).place(np.array([math.cos(math.radians(15.)), math.sin(math.radians(15.)), 0.]))
    for k in range(60):
        curios.see(t + k / 10, frame, head(), (), [(x - .05, y - .05, x + .05, y + .05, .9)] if k % 10 == 0 else None)
    assert [(round(s.bearing), round(s.elevation), s.pull) for s in curios.spots] == [(15, 0, pytest.approx(.9, abs=.02))]


def test_the_eyes_feed_it_and_a_new_day_begins_without_a_room():
    eyes = Watching(CAMERA, curious=True, command=["none"])
    answer = dict(faces=[], bodies=[], hands=[])
    eyes._ask = lambda parts, within: answer
    t = 100.
    for k in range(60):
        eyes.offer_frame(picture(head()), received_at=t + k / 10 + .4, taken_at=t + k / 10, pose=head())
        eyes._look()
    assert len(eyes.curios.spots) >= 3 and eyes.curios.fault is None and KNOWN < 60 / 8
    eyes.forget(200.)
    assert eyes.curios.spots == () and Watching(CAMERA, command=["none"]).curios is None
