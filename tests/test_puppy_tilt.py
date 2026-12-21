import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from loopy.motion.body import Pose
from loopy.perception.fusion import Calibration
from loopy.perception.puppy_tilt import PuppyTilt, eye_line_tilt


@pytest.mark.parametrize("person", [0, 20, -20])
@pytest.mark.parametrize("head", [-12, 0, 12])
def test_stationary_face_keeps_its_tilt_when_the_camera_rolls(person, head):
    calibration = Calibration.pinhole(width=640, height=360)
    rotation = Rotation.from_euler("x", head, degrees=True).as_matrix() @ calibration.T_head_cam[:3, :3]
    dy, dz = math.cos(math.radians(person)), math.sin(math.radians(person))
    eyes = []
    for sign in (1, -1):
        point = rotation.T @ [1., sign*.05*dy, sign*.05*dz]
        uv = calibration.K @ (point / point[2])
        eyes.append(uv[:2] / [640, 360])
    assert eye_line_tilt(eyes, (head, 0., 0.), calibration) == pytest.approx(person)


@pytest.mark.parametrize("direction,sign", [("mirror", 1), ("opposite", -1)])
def test_tilt_answers_once_then_releases_and_can_answer_again(direction, sign):
    rule = PuppyTilt(direction)
    base = Pose(right=-10, left=10)
    def step(t, angle, allowed=True):
        candidate = SimpleNamespace(tilt=angle) if angle is not None else None
        return rule.step(t, base, candidate, t, allowed=allowed)

    first = apex = None
    for tick in range(58):
        t = tick / 20
        pose = step(t, 0. if t < .4 else 20.)
        if rule.phase == "tilted" and first is None and (pose.right != base.right or pose.left != base.left):
            first = pose
        if t == 1.4:
            apex = pose
    assert first is not None and first.roll == 0.
    assert apex.roll == pytest.approx(sign*15.)
    assert pose == base and rule.responses == 1
    for tick in range(58, 83):
        t = tick / 20
        pose = step(t, 0. if t < 3.35 else -16.)
    assert rule.responses == 2 and pose.roll == pytest.approx(-sign*12.)
    assert step(4.2, -16., allowed=False) == base


def test_missing_face_or_stale_frame_cannot_trigger_or_keep_a_tilt():
    r = PuppyTilt("mirror")
    base = Pose()
    for tick in range(22):
        t = tick / 15
        r.step(t, base, SimpleNamespace(tilt=2. if t < .4 else -18.), t, allowed=True)
    assert r.responses == 1
    for now in (1.9, 2.5, 3.):
        result = r.step(now, base, SimpleNamespace(tilt=-18.), 1.4, allowed=True)
    assert result == base and r.phase == "waiting" and not r.armed


@pytest.mark.parametrize("end_angle", [0., -20.])
def test_straightening_or_crossing_to_the_other_side_releases_early(end_angle):
    rule = PuppyTilt("mirror")
    base = Pose()
    for tick in range(27):
        t = tick / 20
        angle = 0. if t < .4 else 20. if t < .95 else end_angle
        rule.step(t, base, SimpleNamespace(tilt=angle), t, allowed=True)
    assert rule.phase == "return" and rule.responses == 1
    assert rule.step(1.85, base, SimpleNamespace(tilt=end_angle), 1.85, allowed=True) == base


def test_near_upright_reference_handles_a_persons_resting_tilt():
    r = PuppyTilt("mirror")
    base = Pose()
    for t, angle in ((0., 8.), (.24, 8.), (.4, 20.), (.8, 20.)):
        r.step(t, base, SimpleNamespace(tilt=angle), t, allowed=True)
    assert r.armed and r.responses == 0 and r.neutral == 8.
    for t in (1., 1.1, 1.4, 2.):
        pose = r.step(t, base, SimpleNamespace(tilt=28.), t, allowed=True)
    assert r.responses == 1 and pose.roll == pytest.approx(15.)


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("conversational", [False, True])
def test_eye_contact_survives_centering_and_tilt_borrows_pitch_only_while_moving(direction, conversational):
    from loopy.motion.body import BodyState
    from loopy.motion.motion import Motion
    from loopy.motion.reach import CLEARANCE_MM
    from loopy.perception.attention import (
        Attention,
        Candidate,
        Face,
        GazeFollower,
        Observation,
    )

    motion = Motion(track=True, reach_model="refined")
    motion.body.state = BodyState.AWAKE
    motion.attention = Attention(responsive=True, conversational=conversational)
    motion.gaze_follower = GazeFollower(max_speed=42, responsive=True)
    motion.body_policy = SimpleNamespace(
        effect=None, can_follow_face=lambda now: True, visual_yields=lambda now: False,
        sample=lambda now, hold: hold, ears_in_motion=lambda now: False,
    )
    # Model the late, low proposal seen in the v62 replay. The learned
    # gate can still decline a face. Conversation debounces both axes.
    motion.face_pursuit = SimpleNamespace(
        step=lambda obs, now, *args: Face(2., -8., now) if obs.candidates else None,
        prefer_association=lambda obs, now: False,
    )
    motion.puppy_tilt = PuppyTilt("mirror")
    poses = []
    for i in range(310):
        now = 100 + i * .02
        if i % 4 == 0:
            # The camera pitches with the head. A stationary face approaches
            # center gradually, staying in the same associated track.
            top = .36 + (-14. - motion.pose.pitch) / 58.
            face = Candidate(.4, top, .2, .28, .99, 0., -14.,
                             direction * 25. if 160 <= i < 240 else 0.)
            motion.observation = Observation(i, now, (face,))
        poses.append(motion.step(now, .02))
        assert motion.reach.table.box_gap(motion.reach.last_box) >= CLEARANCE_MM - 1e-6
    assert max(abs(p.pitch + 14.) for p in poses[95:160] + poses[-25:]) < .3
    assert poses[-1].yaw == pytest.approx(0. if conversational else 2., abs=.2)
    assert 10. <= max(direction * p.roll for p in poses) <= 15.
    assert 0.5 < max(p.pitch + 14. for p in poses[160:]) <= 5.1
    assert motion.puppy_tilt.responses == 1
    assert abs(poses[-1].roll) < .1
    motion.observation = Observation(311, 106.22, ())
    motion.step(106.22, .02)
    assert not motion.gaze_follower.active


@pytest.mark.parametrize("busy_from", [0, 20])
def test_an_ear_plan_owns_the_antenna_without_cancelling_the_head_tilt(busy_from):
    rule = PuppyTilt("mirror")
    rolls = []
    for tick in range(55):
        t = tick / 20
        base = Pose(right=-tick)
        busy = busy_from <= tick < 28
        pose = rule.step(t, base, SimpleNamespace(tilt=0. if t < .4 else 20.), t,
                         allowed=True, ears_free=not busy)
        if tick >= busy_from:
            assert pose.right == base.right
        rolls.append(pose.roll)
    assert rule.responses == 1 and max(rolls) == pytest.approx(15.)
    assert rule.phase == "waiting" and pose == base


def test_turned_body_keeps_high_face_bearing_with_mirroring_enabled():
    from loopy.motion.motion import Motion
    from loopy.perception.attention import Face

    motion = Motion(track=True)
    motion.pose = Pose(body=-8.84)
    face = Face(2.75, -20., 0.)
    target = motion._reachable_face(face)
    motion.puppy_tilt = PuppyTilt("mirror")
    assert motion._reachable_face(face) == target
    assert target.yaw == 2.75


@pytest.mark.asyncio
async def test_tracker_blends_horizontal_aim_and_targets_the_eye_line():
    from loopy.motion.motion import FaceTracker

    calibration = Calibration.pinhole(width=320, height=240)
    tracker = FaceTracker(calibration=calibration)
    pose = (0.,) * 9
    eyes = [(.53, .43), (.61, .43)]

    async def detect(frame, at):
        return [(96, 60, 128, 120, .9, eyes)]

    tracker.detector = SimpleNamespace(SIZE=(320, 240), detect=detect)
    face, = await tracker.detect(np.zeros((240, 320, 3)), 1., None, pose=pose)
    wanted = calibration.gaze(pose, 430., 535.)
    assert (face.yaw, face.pitch) == pytest.approx(wanted)


def test_calibrated_face_follow_corrects_small_persistent_yaw_error_only():
    from loopy.perception.attention import Attention, Candidate, Face

    attention = Attention(yaw_band=(2.6, 1.1))
    attention.face = Face(0., 0., 0.)
    candidate = Candidate(.4, .3, .2, .3, .9, -3., -2.)
    assert attention._comfortable_angles(candidate, .1) == (0., 0.)
    assert attention._comfortable_angles(candidate, .3) == pytest.approx((-1.9, 0.))


@pytest.mark.parametrize("person", [0., 18., -18.])
@pytest.mark.parametrize("azimuth", [-24., 24.])
def test_off_center_face_roll_is_relative_to_gravity_at_its_bearing(person, azimuth):
    calibration = Calibration.pinhole(width=640, height=360)
    head = (12., -15., 0.)
    camera = Rotation.from_euler("xyz", head, degrees=True).as_matrix() @ calibration.T_head_cam[:3, :3]
    az, el = np.deg2rad([azimuth, 14.])
    forward = np.array([np.cos(az)*np.cos(el), np.sin(az)*np.cos(el), np.sin(el)])
    left = np.array([-np.sin(az), np.cos(az), 0.])
    eye_axis = left * np.cos(np.deg2rad(person)) + np.cross(forward, left) * np.sin(np.deg2rad(person))
    eyes = []
    for sign in (-1, 1):
        ray = camera.T @ (forward + sign * .04 * eye_axis)
        eyes.append((calibration.K @ (ray / ray[2]))[:2] / [640, 360])
    assert eye_line_tilt(eyes, head, calibration) == pytest.approx(person, abs=.001)


def test_landmark_spikes_and_repeating_a_frame_do_not_fire_a_tilt():
    rule = PuppyTilt("mirror")
    base = Pose()
    for i in range(12):
        t = i / 15
        angle = 37. if i == 8 else 1.
        rule.step(t, base, SimpleNamespace(tilt=angle), t, allowed=True)
    for i in range(30):
        rule.step(.80 + i*.02, base, SimpleNamespace(tilt=40.), .80, allowed=True)
    rule.step(1.5, base, SimpleNamespace(tilt=40.), 1.5, allowed=True)
    assert rule.responses == 0


@pytest.mark.parametrize("gap,second,answers", [(1.62, -38., 2), (1.62, 22., 1), (2.3, -38., 1)])
def test_opposite_tilt_after_the_camera_briefly_loses_the_eyes(gap, second, answers):
    rule = PuppyTilt("mirror")

    def observe(t, angle):
        candidate = SimpleNamespace(tilt=angle) if angle is not None else None
        return rule.step(t, Pose(), candidate, t, allowed=True)

    for tick in range(25):
        observe(tick / 10, 0. if tick < 4 else 18.)
    assert rule.responses == 1
    for tick in range(1, int(gap * 10)):
        observe(2.4 + tick / 10, None)
    for tick in range(11):
        pose = observe(2.4 + gap + tick / 10, second)
        if tick < 2:
            assert rule.responses == 1
    assert rule.responses == answers
    assert pose.roll == pytest.approx(-15. if answers == 2 else 0.)


def test_a_lean_on_first_sight_is_not_an_upright_reference():
    rule = PuppyTilt("mirror")
    for tick in range(20):
        rule.step(tick / 10, Pose(), SimpleNamespace(tilt=13. if tick < 10 else 0.), tick / 10, allowed=True)
        if tick < 10:
            assert rule.neutral is None
    assert rule.neutral == 0. and rule.responses == 0
