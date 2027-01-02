"""Whether Loopy still stands where it stood, from a drawn room and a pretended motion sensor."""

import asyncio
import itertools
import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from loopy.perception.footing import Balance, Landmarks, apart, drift, points
from loopy.perception.fusion import Calibration

CAMERA = Calibration([[862., 0, 640], [0, 868., 360], [0, 0, 1]], None, 1280, 720)


class Room:
    """A papered wall all round, seen from wherever the foot is turned to."""

    def __init__(self, seed=0):
        self.noise = np.random.default_rng(seed)
        self.wall = sum(cv2.resize(self.noise.integers(0, 255, (100 // n, 720 // n), np.uint8), (7200, 1000), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 3 for n in (1, 2, 5))

    def picture(self, yaw, pitch=0., standing=0., people=(), light=1.):
        """What the camera sees with the head turned so far, on a foot that was turned by ``standing`` degrees to its left."""
        u, v = np.meshgrid(np.arange(640) * 2 + 1., np.arange(360) * 2 + 1.)
        rays = np.stack(((u - 640) / 862, (v - 360) / 868, np.ones_like(u)), -1) @ CAMERA.turn((0., pitch, yaw + standing, 0, 0, 0, 0, 0, 0)).T
        left, up = np.degrees(np.arctan2(rays[..., 1], rays[..., 0])), np.degrees(np.arctan2(rays[..., 2], np.hypot(rays[..., 0], rays[..., 1])))
        frame = cv2.remap(self.wall, (((360 - left) % 360) * 20).astype(np.float32), ((25 - up) * 20).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        for x, shade in people:
            cv2.rectangle(frame, (int(x) - 90, 60), (int(x) + 90, 360), float(shade), -1)
        return np.clip(frame * light + self.noise.normal(0, 3, frame.shape), 0, 255).astype(np.uint8)


def look(marks, room, now, yaw, off=0., **how):
    """One look with the head turned to ``yaw``, which it knows to a degree or so only."""
    return marks.see(now, points(room.picture(yaw + off, **how), (0., 0., yaw, 0, 0, 0, 0, 0, 0), CAMERA), yaw)


def learnt(room):
    marks, now = Landmarks(), 0.
    for yaw in (-50, -25, 0, 25, 50, 0):
        assert look(marks, room, now := now + 1., yaw, room.noise.normal(0, .5)) is None
    return marks, now


def test_a_point_is_where_it_is_however_the_head_is_turned():
    room = Room()
    a, b = (points(room.picture(yaw, pitch), (0., pitch, yaw, 0, 0, 0, 0, 0, 0), CAMERA) for yaw, pitch in ((0., -6.), (30., 8.)))
    by, many, share = drift(a, b)
    assert abs(by) < .3 and many > 50 and share > .6


@pytest.mark.parametrize("by", [-120., -83., -44., -6., 12., 44., 83.])
def test_a_turned_foot_is_noticed_and_by_how_much(by):
    room = Room(int(abs(by)))
    marks, now = learnt(room)
    news = [look(marks, room, now := now + 1, yaw, room.noise.normal(0, .5), standing=by) for yaw in (0, 5, -28, 30, -50, 50, 0, 20)]
    told = [n for n in news if n is not None]
    assert len(told) == 1 and abs(apart(told[0][0], by)) < 2. and told[0][1] > now - 8
    # From then on the room is where it is seen now.
    assert all(look(marks, room, now := now + 1, yaw, standing=by) is None for yaw in (-40, 0, 40, 20)) and not marks.odd and marks.moves == 1


def test_one_turn_is_told_once_though_it_looked_far_aside_right_after_it():
    """What it saw there first is not taken for a part of the room as it was, or the same turn is told again and again, there and back."""
    room, now = Room(11), 0.
    marks = Landmarks()
    for yaw in (0, -6, 50):
        look(marks, room, now := now + 1, yaw)
    news = [look(marks, room, now := now + 1, yaw, standing=-30.) for yaw in (-50, -61, 64, 64, 25, -26, -50, 17, 50, -17, 0, 30)]
    assert [n[0] for n in news if n is not None] == [pytest.approx(-30, abs=2)] and all(group == 0 for _, _, group in marks.looks.values())


def test_people_who_come_and_go_and_an_evening_are_no_reason():
    room = Room(3)
    marks, now = learnt(room)
    for i in range(60):
        people = [(100 + 9 * i, 200), (560 - 7 * i, 60)][:1 + i % 2]
        assert look(marks, room, now := now + 1, float(room.noise.uniform(-50, 50)), room.noise.normal(0, .7), people=people, light=1 - i / 90) is None
    assert all(look(marks, room, now := now + 1, 0., people=[(x, 90) for x in range(0, 700, 150)]) is None for _ in range(30))  # somebody stands right before it
    assert all(look(marks, room, now := now + 1, yaw, light=.01) is None for yaw in (-40, 0, 40) * 8) and marks.moves == 0


def test_another_room_is_another_room():
    marks, now = learnt(Room(5))
    other = Room(6)
    news = [look(marks, other, now := now + 1, yaw) for yaw in (0, 25, 50, -25, -50, 10, -10, 38, -38) * 3]
    assert [n[0] for n in news if n is not None] == [None]


def test_after_a_doubt_it_says_that_nothing_has_changed():
    room = Room(7)
    marks, now = learnt(room)
    marks.doubt()
    assert look(marks, room, now, 10)[0] == 0. and look(marks, room, now + 1, 10) is None


# The motion sensor.

def readings(yaw, foot, height=None, seconds=6., mount=(20., -35., 70.), drift=.8, own_z=None, seed=0, by_itself=(.1, -.15, .15)):
    """What the chip on the board in the head tells fifty times a second, mounted however it likes, while head and foot do this. ``by_itself`` is
    what it pulls when nothing does, in m/s2, half as much as its data sheet allows."""
    rng, t = np.random.default_rng(seed), np.arange(0, seconds, .02)
    chip = Rotation.from_euler("xyz", mount, degrees=True)
    head = np.array([yaw(x) for x in t])
    whole = head + np.array([foot(x) for x in t])
    z = np.array([(height(x) if height else 0.) + (own_z(x) if own_z else 0.) for x in t])
    lift = np.gradient(np.gradient(z, .02), .02)
    for i, x in enumerate(t):
        turned = Rotation.from_euler("z", whole[i], degrees=True) * chip
        spin = turned.inv().apply([0, 0, math.radians(np.gradient(whole, .02)[i])]) + math.radians(drift) * np.array([.3, -.5, .8]) + rng.normal(0, .003, 3)
        pull = turned.inv().apply([0, 0, 9.81 + lift[i]]) + by_itself + rng.normal(0, .06, 3)
        q = turned.as_quat()
        yield x, dict(quaternion=[q[3], *q[:3]], gyroscope=spin.tolist(), accelerometer=pull.tolist(), temperature=30.), head[i], own_z(x) if own_z else 0.


def step(at, seconds, size):
    return lambda t: size * (0 if t < at else 1 if t > at + seconds else .5 - .5 * math.cos(math.pi * (t - at) / seconds))


def felt(*args, **how):
    balance = Balance()
    return [t for t, reading, yaw, z in readings(*args, **how) if balance.feel(t, reading, yaw, z)]


def test_somebody_who_turns_or_lifts_it_is_felt():
    def still(t):
        return 0.

    def looks(t):
        return 40 * math.sin(1.5 * t)
    for own in (still, looks):
        assert felt(own, step(2., 1.2, 45.)) and felt(own, step(2., .8, -20.))
        assert felt(own, still, lambda t: step(12., .5, .15)(t) - step(13., .5, .15)(t), seconds=15.)
    [at] = felt(looks, step(2., 1.2, 45.))
    assert 2.5 < at < 4.5


def test_its_own_movements_and_a_push_at_the_desk_are_not():
    def still(t):
        return 0.
    for seed in range(4):
        def dance(t, seed=seed):
            return 30 * math.sin(2 * t + seed) + 12 * math.sin(7 * t)
        assert not felt(dance, still, own_z=lambda t: .01 * math.sin(2 * math.pi * 2 * t), seconds=20., seed=seed)
        assert not felt(still, lambda t: 5 * math.exp(-4 * abs(t - 2)) * math.sin(25 * t), seed=seed)  # it shakes and is where it was
    assert not felt(still, still, seconds=20.)  # and a chip that pulls a little by itself is not lifted for ever
    assert Balance().feel(0., dict(quaternion=None), 0., 0.) is False


def test_nothing_is_felt_while_her_own_body_turns_and_what_was_done_meanwhile_is_felt_after_it():
    swings = step(6., 1.5, 70.)

    def told(foot, body):
        balance = Balance()
        return [t for t, reading, yaw, z in readings(swings, foot, seconds=14.) if balance.feel(t, reading, yaw, z, body(t))]
    balance = Balance()
    assert not told(lambda t: 0., swings) and not told(step(6., 1.5, -7.), swings)  # it may push its foot along a little
    long = step(6., 3.5, 100.)  # and also when she takes her time
    [after] = (t for t, reading, yaw, z in readings(long, step(5.8, .8, 60.), seconds=14.) if balance.feel(t, reading, yaw, z, long(t)))
    assert 9.7 < after < 11.
    [soon], [late] = told(step(5.8, .8, 60.), lambda t: 0.), told(step(5.8, .8, 60.), swings)  # as if only the head turned, and with the body under it
    assert soon < 7.5 < 8. < late < 9.5


def test_the_lookout_tells_the_sensor_how_her_body_turns():
    from loopy.runtime.lookout import Lookout
    told = []
    lookout = SimpleNamespace(landed=None, policy=SimpleNamespace(read_pose=lambda: SimpleNamespace(yaw=30., z=.01, body=20.)), balance=SimpleNamespace(feel=lambda *what: told.append(what)))
    Lookout.feel(lookout, 5., "a reading")
    assert told == [(5., "a reading", 30., .01, 20.)]


@pytest.mark.parametrize("reading", [None, dict(quaternion=[1., 0., 0., 0.])])
async def test_the_log_says_once_whether_there_is_a_motion_sensor(caplog, reading):
    """A robot that sent no readings was taken for one that nobody ever moves, and no line told of it."""
    from loopy.runtime.app import feel_moved
    seen = []
    clock = itertools.count(step=4.)
    lookout = SimpleNamespace(clock=lambda: next(clock), feel=lambda now, r: seen.append(r))
    with caplog.at_level("INFO"):
        task = asyncio.create_task(feel_moved(lookout, SimpleNamespace(imu=reading), interval=0.))
        while len(seen) < 30:
            await asyncio.sleep(0)
        task.cancel()
    told = [r.message for r in caplog.records if "otion sensor" in r.message]
    assert len(told) == 1 and told[0].startswith("No motion") == (reading is None)
