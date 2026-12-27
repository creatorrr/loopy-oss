"""The simulated body and camera must be wrong in the ways the real ones are."""

import os
from dataclasses import astuple
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from body_gym.controller import Writer, pack
from body_gym.v70.contract import CAMERA_LAG_S, HZ, SERVO_LAG_S, TRACK_FPS
from body_gym.v70.plant import (
    EARS,
    GEARS,
    SERVO,
    CameraDelay,
    Plant,
    attach,
    joints,
    world,
)

YAW, PITCH, BODY = 2, 1, 3
V62 = Path(os.environ.get("LOOPY_V62_CHECKPOINT", Path(__file__).resolve().parents[4]
                          / ".loopy-release/controller/v62/checkpoint"))


def command(**axes):
    row = np.zeros(9)
    for name, value in axes.items():
        row[dict(yaw=YAW, pitch=PITCH, body=BODY)[name]] = value
    return row


def hold(plant, row, seconds):
    return np.array([plant.step(row) for _ in range(round(seconds * HZ))])


def test_poses_survive_the_torso_frame():
    poses = np.random.default_rng(0).uniform(-1, 1, (50, 9)) * [20, 20, 60, 80, 90, 90, .02, .02, .02]
    np.testing.assert_allclose(world(joints(poses)), poses, atol=1e-9)


def test_a_turn_arrives_when_the_robot_does():
    plant = Plant()
    path = hold(plant, command(body=30), 1.5)[:, BODY]
    final = path[-1]
    assert abs(final - 30) < 4
    assert np.ptp(path[:3]) < .01  # nothing can move before the command has reached the motors
    half = np.argmax(path > final / 2) / HZ
    assert .7 * SERVO_LAG_S < half < 1.3 * SERVO_LAG_S


def test_yaw_stops_short_on_the_side_it_came_from_and_a_nod_loosens_it():
    from_left, from_right = Plant(), Plant()
    hold(from_left, command(yaw=20), 2)
    hold(from_right, command(yaw=-20), 2)
    left, right = hold(from_left, command(), 2)[-1, YAW], hold(from_right, command(), 2)[-1, YAW]
    assert 2 < left - right < 2 * SERVO.band[YAW] + .1
    for k in range(50):
        from_left.step(command(pitch=10 * np.sin(k / 4)))
    assert abs(from_left.measured[YAW] - SERVO.offset[YAW]) < abs(left - SERVO.offset[YAW]) - .5


def ears(plant, right, left):
    """The two ears as read, in degrees out, while the command goes through these."""
    rows = np.zeros((len(right), 9))
    rows[:, EARS] = np.stack([-np.asarray(right, float), left], axis=1)
    plant.reset(rows[0])
    return np.array([plant.step(row) for row in rows], float)[:, EARS] * [-1, 1]


def stands(path):
    """(ticks, place) of every time an ear stood for a fifth of a second."""
    edges = np.flatnonzero(np.diff(np.r_[False, abs(np.diff(path)) < .2, False].astype(int)))
    return [(b - a, path[a:b].mean()) for a, b in edges.reshape(-1, 2) if b - a >= 10]


def test_an_ear_that_is_asked_to_creep_stands_and_falls_and_a_quick_one_arrives():
    """As on the robot, 25 December: the command swayed smoothly, the ears went in steps, and the left one stood for 18 s and fell 5.6 degrees."""
    t = np.arange(0, 60, 1 / HZ)
    sway = 10 + 2.5 * np.sin(2 * np.pi * .16 * t) + 1.5 * np.sin(2 * np.pi * .3 * t)
    right, left = ears(Plant(), sway, sway).T
    for path, longest, slip in ((right, 1., 1.), (left, 4., 3.)):
        still = stands(path[HZ:])
        assert .5 < sum(n for n, _ in still) / len(path) < .95 and max(n for n, _ in still) > longest * HZ
        assert max(abs(b - a) for (_, a), (_, b) in zip(still, still[1:], strict=False)) > slip
    assert abs(right[10:] - sway[:-10]).max() < 2.5  # only the left one has a worn place
    ease = (1 - np.cos(np.pi * np.clip((t[:100] - .2) / .4, 0, 1))) / 2
    gone = ears(Plant(), 20 + 20 * ease, 60 - 30 * ease)
    assert abs(gone[-1] - (40, 30)).max() < 1.5 and np.ptp(gone[-50:], axis=0).max() < .3


def test_ears_are_read_in_steps_and_shiver_only_after_a_dash():
    path = ears(Plant(), np.r_[np.full(50, 25.), np.full(100, 60.)], np.full(150, 20.))
    assert abs(path / GEARS.step - np.round(path / GEARS.step)).max() < 1e-3
    assert np.ptp(path[:50], axis=0).max() == 0 and np.ptp(path[:, 1]) == 0
    assert np.ptp(path[-30:, 0]) <= GEARS.step + 1e-6


def test_an_ear_that_dashes_to_upright_shivers_there_for_as_long_as_it_stands_and_beside_it_soon_stops():
    """The motors' own readings after a gesture, 25 December: a degree from side to side for as long as
    the command stood within 4 degrees of upright, and nothing at 10."""
    ease = (1 - np.cos(np.pi * np.clip((np.arange(200) / HZ - .2) / .15, 0, 1))) / 2
    shivers = lambda to: np.ptp(ears(Plant(), 45 + (to - 45) * ease, np.full(200, 20.))[-50:, 0])  # noqa: E731
    assert .6 < shivers(1.) < 1.1 and .6 < shivers(-2.) < 1.1
    assert shivers(9.) <= GEARS.step + 1e-6


def test_the_head_of_every_robot_is_what_it_was_before_the_ears_had_gears():
    before = {None: [.7322, 4.6214, -7.3275, 6.0794], 3: [.693, 5.6757, -6.5012, 6.0804], 7: [.3969, 4.333, -8.2197, 5.6767]}
    rows = np.cumsum(np.random.default_rng(1).normal(0, .5, (150, 9)) * [1, 1, 1, 1, 1, 1, 0, 0, 0], axis=0)
    for seed, last in before.items():
        plant = Plant(seed)
        assert np.array([plant.step(r) for r in rows])[-1, [0, 1, 2, 3]] == pytest.approx(last, abs=1e-3)


def test_seeds_give_different_robots_that_replay_exactly():
    rows = np.cumsum(np.random.default_rng(1).normal(0, .5, (150, 9)) * [1, 1, 1, 1, 1, 1, 0, 0, 0], axis=0)
    run = lambda seed: np.array([p.step(r) for p in [Plant(seed)] for r in rows])  # noqa: E731
    np.testing.assert_array_equal(run(3), run(3))
    spread = np.std([run(s)[-1, YAW] for s in range(12)])
    assert .3 < spread < 6


def test_pictures_arrive_in_order_late_and_carry_the_pose_they_were_taken_from():
    for seed in range(6):
        camera, polled = CameraDelay(seed), CameraDelay(seed)
        seen = []
        for k in range(20 * HZ):
            t = k / HZ
            for c in (camera, polled):
                c.record(t, command(yaw=20 * np.sin(t)))
            if got := camera.available(t):
                exposure, pose = got
                assert t - exposure > .2  # never a picture from the future, or from now
                assert abs(pose[YAW] - 20 * np.sin(exposure)) < .01
                seen.append((t, exposure))
        exposures = np.array(seen)[:, 1]
        assert (np.diff(exposures) >= 0).all()
        assert polled.available(t)[0] == exposures[-1]  # how often anyone looks changes nothing
        fresh = np.array(seen)[np.r_[True, np.diff(exposures) > 0]]
        assert abs(np.median(fresh[:, 0] - fresh[:, 1]) - CAMERA_LAG_S) < .09
        assert len(np.unique(exposures)) > .9 * 19 * TRACK_FPS


def test_an_attached_plant_changes_what_is_felt_and_never_what_is_commanded():
    action = pack([(dict(yaw_deg=20., pitch_deg=-8.), .5, .1), (dict(yaw_deg=-10.), .5, .1)])

    def play(plant):
        writer = Writer()
        if plant:
            assert attach(writer, plant) is writer
        commands, felt = [], []
        for k in range(250):
            if k == 5:
                writer.submit(action)
            if k in (120, 160, 200):
                writer.cancel()  # must hold the command, not walk it toward the sagging head
            felt.append(writer.step(k / HZ))
            commands.append(astuple(writer.motion.pose))
        assert np.allclose(astuple(writer.measured), felt[-1])
        assert np.degrees(np.arcsin(-writer.matrix[2, 0])) == pytest.approx(felt[-1][PITCH], abs=.05)
        return np.array(commands), np.array(felt)

    ideal, _ = play(None)
    real, felt = play(Plant(seed=5))
    np.testing.assert_allclose(real, ideal, atol=.01)
    assert np.abs(felt - real)[:, YAW].max() > 3


def looks(rng, seconds):
    """Quick glances around a room with short rests, roll, pitch and yaw at 50 Hz."""
    rows, at = [], np.zeros(3)
    while len(rows) < seconds * HZ:
        goal = rng.uniform([-4, -9, -16], [4, 9, 16])
        ease = (1 - np.cos(np.linspace(0, np.pi, int(rng.uniform(.35, .9) * HZ)))) / 2
        rows += [*(at + (goal - at) * ease[:, None]), *[goal] * int(rng.uniform(.1, 1.6) * HZ)]
        at = goal
    return np.array(rows[:seconds * HZ])


def glances(detector, seed, *, visitor=False, **options):
    """Decisions out of 76 in which the shipped detector sees something move. Nothing does without a visitor."""
    from body_gym.scene import FLIP, H, W, backdrop
    from scipy.spatial.transform import Rotation

    from loopy.motion.body import Pose
    from loopy.motion.body_policy import BodyPolicy

    room, picture = backdrop(Path(os.environ["LOOPY_GYM_BAKES"]) / "home-office/room")
    k = np.array([[215.5, 0, 160], [0, 217., 90], [0, 0, 1]])  # the wireless camera's measured focal length
    mount = np.asarray(room["camera"]["head_from_optical_rub"]) @ FLIP
    plant, camera, now = Plant(seed), CameraDelay(seed), [0.]
    host = SimpleNamespace(clock=lambda: now[0], outputs=SimpleNamespace(motion_ready=True))
    body = BodyPolicy(host, SimpleNamespace(uses_conversation=True, uses_visual_interest=True),
                      lambda: Pose(*map(float, plant.measured)), camera_fps=4, **options)
    body.visual_camera = dict(k=k.tolist(), mount=mount.tolist())
    rng, last, seen_moving = np.random.default_rng(seed), None, 0
    toy = rng.integers(0, 256, (6, 5, 3), np.uint8).repeat(5, 0).repeat(5, 1)
    path = looks(rng, 22) * (not visitor)
    for tick, (roll, pitch, yaw) in enumerate(path):
        now[0] = tick / HZ
        row = np.zeros(9)
        row[:3] = roll, pitch, yaw
        camera.record(now[0], plant.step(row))
        got = camera.available(now[0])
        if got and got[0] != last:
            last, pose = got
            turned = Rotation.from_euler("xyz", pose[:3], degrees=True).as_matrix() @ mount[:3, :3]
            view = cv2.warpPerspective(picture, k @ turned.T @ mount[:3, :3] @ np.linalg.inv(room["wide_K"]), (W, H))
            if visitor:
                x = int(140 + 110 * np.sin(1.3 * last))
                view[90:120, x:x + 25] = toy
            body.offer_frame(cv2.cvtColor(view, cv2.COLOR_RGB2BGR), now[0], None)
        if now[0] > 2 and tick % 13 == 0:
            seen = body.observation(now[0])
            seen_moving += any(detector.locate(seen, offset=age) is not None for age in (0, 1))
    return seen_moving


@pytest.mark.skipif(not (V62 / "visual-interest.pt").is_file() or "LOOPY_GYM_BAKES" not in os.environ,
                    reason="needs the v62 checkpoint and a baked room")
def test_a_still_room_stays_still_while_the_head_moves():
    from body_gym.visual_interest import VisualInterest

    detector = VisualInterest(V62 / "visual-interest.pt")
    assert min(glances(detector, seed) for seed in (0, 1)) > 20  # the fault: poses taken at receipt
    assert max(glances(detector, seed, camera_lag=CAMERA_LAG_S) for seed in (0, 1)) <= 1
    assert glances(detector, 0, visitor=True, camera_lag=CAMERA_LAG_S) > 20  # and a real mover is still seen
