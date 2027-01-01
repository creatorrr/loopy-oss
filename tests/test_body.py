"""Commanded paths only. These tests cannot establish shell clearance/tracking."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from loopy.motion.body import AWAKE, LOW, SLEEP, BodyState, Pose
from loopy.motion.expression import CLAMP, FIELDS, SLEW
from loopy.motion.motion import Face, Motion
from loopy.motion.reach import refined


def advance(motion, seconds):
    poses = []
    for _ in range(round(seconds / 0.02)):
        before = motion.pose
        pose = motion.step(motion.now + 0.02, 0.02)
        for field in FIELDS:
            assert abs(getattr(pose, field) - getattr(before, field)) <= SLEW[field] * .02 + 1e-8
        poses.append(pose)
    return poses


def test_sleep_baseline_matches_sdk_matrix_not_conversation_clamp():
    matrix = Rotation.from_euler("xyz", [SLEEP.roll, SLEEP.pitch, SLEEP.yaw], degrees=True)
    np.testing.assert_allclose(matrix.as_matrix(),
                              [[.911, .004, .413], [-.004, 1, -.001], [-.413, -.001, .911]],
                              atol=.0005)
    assert SLEEP.z == -.044 and SLEEP.x == -.021
    np.testing.assert_allclose(np.deg2rad([SLEEP.right, SLEEP.left]), [-3.05, 3.05])
    assert abs(SLEEP.z) > CLAMP["z"] and abs(SLEEP.right) > CLAMP["right"]


def test_wind_down_holds_tucked_then_unfurls_while_lifting():
    motion = Motion(Pose(yaw=35, body=20, roll=8), sway=False)
    assert motion.wind_down()
    advance(motion, 8)
    assert motion.body.state == BodyState.ASLEEP
    assert motion.pose == SLEEP
    token = motion.body.sleep_generation
    motion.face = Face(40, -20, motion.now + 2)
    motion.expression.hear_playback(np.full(480, .2), motion.now)
    assert "unavailable" in motion.submit("nod")
    assert "unavailable" in motion.express("startle")
    assert all(p == SLEEP for p in advance(motion, 1))
    assert motion.wake_body()
    assert not motion.body.permits_sleep(token)
    advance(motion, .2)
    assert motion.body.phase == "lift"
    assert motion.pose.right == SLEEP.right and motion.pose.left == SLEEP.left
    assert SLEEP.z < motion.pose.z < AWAKE.z
    advance(motion, .4)
    assert motion.body.phase == "lift"
    assert SLEEP.z < motion.pose.z < AWAKE.z
    assert SLEEP.right < motion.pose.right < AWAKE.right
    assert AWAKE.left < motion.pose.left < SLEEP.left
    advance(motion, 5)
    assert motion.body.state == BodyState.AWAKE
    assert all(abs(getattr(motion.pose, f)) <= CLAMP[f] for f in FIELDS)


@pytest.mark.parametrize("elapsed", [.1, 1.5, 2.8, 4.2])
def test_wake_reverses_wind_down_from_current_command_without_jump(elapsed):
    motion = Motion(track=False, sway=False)
    motion.wind_down()
    advance(motion, elapsed)
    before = motion.pose
    assert motion.wake_body()
    assert motion.step(motion.now, 0) == before
    generation = motion.body.generation
    assert not motion.wake_body()
    assert motion.body.generation == generation
    advance(motion, 7)
    assert motion.body.state == BodyState.AWAKE


def to_bed(pose, streaming=True):
    """[(phase, pose)] of every tick from there until she sleeps."""
    motion = Motion(pose, track=False, sway=False, reach_model="refined")
    motion.step(10., 0.)
    motion.body_policy = SimpleNamespace(streaming=streaming, clear_demeanor=lambda: None, reset=lambda **_: None, in_doubt=False)
    motion.pose, path = pose, []
    assert motion.wind_down()
    while motion.body.state != BodyState.ASLEEP:
        assert len(path) < 600
        path.append((None, advance(motion, .02)[0]))
        path[-1] = motion.body.phase, path[-1][1]
    assert motion.pose == SLEEP
    return path


def phases(path):
    return [phase for i, (phase, _) in enumerate(path) if i == 0 or path[i - 1][0] != phase]


def test_with_the_stream_she_lies_down_in_one_movement_that_never_creeps():
    """Every start from rest breaks the sticking motors loose one by one, and that is what trembles."""
    start = Pose(pitch=-9.4, right=-21.5, left=21.5)
    path = to_bed(start)
    assert phases(path) == ["glide", "tuck", "asleep"] and len(path) * .02 < 2.4
    rows = np.array([[getattr(p, f) for f in ("pitch", "z", "x", "left", "right")] for p in [start, *(p for _, p in path)]])
    speed = np.diff(rows, axis=0) / .02 * [1, -1, -1, 1, -1]
    assert (speed > -1e-9).all()  # no axis ever turns back
    assert (speed[5:-15, 0] > 5).all() and (speed[8:-15, 3] > 30).all()  # and none stands or creeps before the last quarter of a second
    old = to_bed(start, streaming=False)
    assert phases(old) == ["center", "goodnight_hold", "tuck", "asleep"] and 4.4 < len(old) * .02 < 4.7  # as ever


@pytest.mark.parametrize("pose, way", [
    (Pose(pitch=-9.4, yaw=12., body=12., right=-8., left=8.), ["glide", "tuck", "asleep"]),
    (Pose(yaw=35., body=30., right=-20., left=20.), ["center", "home", "tuck", "asleep"]),  # a turned torso comes home first
    (Pose(pitch=-9.4, yaw=40., body=25., right=-20., left=20.), ["center", "home", "tuck", "asleep"]),  # also where the shell alone would let her
    (Pose(pitch=14., yaw=-20., roll=6., z=-.006), ["center", "tuck", "asleep"]),  # a low head first comes away from the shell
    (Pose(pitch=12., z=-.022, x=-.01, right=-120., left=120.), ["center", "goodnight_hold", "tuck", "asleep"])])  # half up, with folded ears
def test_she_lies_down_straight_only_where_the_shell_is_clear(pose, way):
    path = to_bed(pose)
    assert phases(path) == way
    if way[0] == "glide":
        out = [p for phase, p in path if phase == "glide"]
        assert all(refined().static_clear(p.roll, p.pitch, p.yaw, p.body, p.x, p.y, p.z) for p in out)
        assert abs(out[-1].z - LOW.z) < .002 and len(out) > 20  # and the writer watches the shell until she goes into it


def test_sleep_can_preempt_wake_and_deferred_sleep_cue_cannot_cross_generations():
    motion = Motion(track=False)
    motion.wind_down()
    advance(motion, 7)
    old_token = motion.body.sleep_generation
    assert motion.body.permits_sleep(old_token)
    assert not motion.wind_down()
    motion.wake_body()
    advance(motion, .8)
    before = motion.pose
    motion.wind_down()
    assert motion.step(motion.now, 0) == before
    advance(motion, 8)
    assert not motion.body.permits_sleep(old_token)
    assert motion.body.permits_sleep(motion.body.sleep_generation)


def test_sleep_reversing_partial_wake_holds_current_antennas_until_head_is_up():
    motion = Motion(track=False, sway=False)
    motion.wind_down()
    advance(motion, 7)
    assert motion.pose == SLEEP
    motion.wake_body()
    advance(motion, .8)
    before = motion.pose
    assert before.z < -.02
    assert SLEEP.right < before.right < AWAKE.right
    assert AWAKE.left < before.left < SLEEP.left
    assert motion.wind_down()

    # Reversal must hold the partly unfolded position while centering the head.
    poses = advance(motion, .5)
    assert motion.pose.z < -.001
    assert all((pose.right, pose.left) == (before.right, before.left) for pose in poses)
    for _ in range(200):
        if motion.body.phase != "center":
            break
        pose = advance(motion, .02)[0]
        assert (pose.right, pose.left) == (before.right, before.left)
    assert motion.body.phase == "goodnight_hold"

    # Verify the first opening occurs with every head coordinate centered,
    # rather than accepting only the eventual sleep endpoint.
    opening_seen = False
    for _ in range(500):
        pose = advance(motion, .02)[0]
        if not opening_seen and (pose.right, pose.left) != (before.right, before.left):
            opening_seen = True
            for field in ("roll", "pitch", "yaw", "body", "x", "y", "z"):
                assert getattr(pose, field) == pytest.approx(getattr(AWAKE, field), abs=1e-8)
        if motion.body.state == BodyState.ASLEEP:
            break
    assert opening_seen
    assert motion.body.state == BodyState.ASLEEP
    assert motion.pose == SLEEP


def test_overlapping_wake_respects_slow_antenna_rate_and_blocks_tracking():
    motion = Motion(SLEEP, sway=False)
    motion.hold_body()
    rates = {**SLEW, "right": 30.0, "left": 30.0}
    assert motion.wake_body(rates)
    for _ in range(1000):
        motion.face = Face(40, -20, motion.now + 2)
        before = motion.pose
        pose = advance(motion, .02)[0]
        if motion.body.state == BodyState.AWAKE:
            break
        for field in ("right", "left"):
            assert abs(getattr(pose, field) - getattr(before, field)) <= 30 * .02 + 1e-8
        assert abs(pose.yaw) <= abs(SLEEP.yaw) + 1e-8
        assert pose.pitch >= 0
    else:
        pytest.fail("Slow wake did not finish")
    assert motion.pose == AWAKE


@pytest.mark.parametrize("right,left", [(170, 175), (-175, -174), (170, -174),
                                        (-349, 10), (-8, -349), (-10, 349)])
def test_wake_rejects_wrong_fold_side_without_moving(right, left):
    motion = Motion(Pose(right=right, left=left), track=False, sway=False)
    motion.hold_body()
    held, generation = motion.pose, motion.body.generation
    assert not motion.wake_body()
    assert motion.body.generation == generation
    assert motion.body.state == BodyState.HELD
    assert all(p == held for p in advance(motion, .5))


def test_normal_park_then_wake_has_opposite_antenna_directions():
    # The slow trial ended here. Park to the correct sides before waking.
    motion = Motion(Pose(right=6.15, left=-20.83), track=False, sway=False)
    assert motion.wind_down()
    advance(motion, 8)
    assert motion.pose == SLEEP
    assert motion.wake_body()
    path = advance(motion, 2.2)
    assert any(p.right > SLEEP.right and p.left < SLEEP.left for p in path)
    assert all(a.right <= b.right + 1e-8 and a.left >= b.left - 1e-8
               for a, b in zip(path, path[1:], strict=False))


def test_hold_overrides_face_and_never_claims_sleep():
    motion = Motion(Pose(roll=4, pitch=15, z=-.02))
    held = motion.pose
    motion.hold_body()
    assert all(p == held for p in advance(motion, 2))
    assert motion.body.state == BodyState.HELD
    assert motion.body.sleep_generation is None
    motion.wake_body()
    advance(motion, 6)
    assert motion.body.state == BodyState.AWAKE


def test_sleep_antenna_transition_is_gentle_from_attended_start_pose():
    # The user identified the antenna transition as jerky. The former path
    # reached 186deg/s and 1887deg/s² from this actual commanded starting pose.
    motion = Motion(Pose(roll=1.56, pitch=-8.081820794518812,
                         yaw=5.105219661027185, right=3.750805460820202,
                         left=-19.898768929043243), track=False, sway=False)
    motion.wind_down()
    speeds, accelerations = [], []
    for _ in range(500):
        phase, previous_velocity = motion.body.phase, motion.vel
        advance(motion, .02)
        if phase == "goodnight_hold":
            for field in ("right", "left"):
                speed = getattr(motion.vel, field)
                speeds.append(abs(speed))
                accelerations.append(abs(speed - getattr(previous_velocity, field)) / .02)
            for field in ("roll", "pitch", "yaw", "body", "x", "y", "z"):
                assert getattr(motion.pose, field) == pytest.approx(0, abs=1e-8)
        if motion.body.state == BodyState.ASLEEP:
            break
    assert speeds and max(speeds) < 75
    assert max(accelerations) < 300
    assert motion.body.state == BodyState.ASLEEP
    assert motion.pose == SLEEP


async def test_disabled_body_requests_cannot_create_motor_writes():
    motion = Motion(enabled=False)
    assert not motion.wind_down() and not motion.wake_body()
    writes = []
    mini = SimpleNamespace(set_target=lambda **kw: writes.append(kw))
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(motion.run(mini), .05)
    assert motion.ticks and not writes
