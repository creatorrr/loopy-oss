import random
from dataclasses import replace
from itertools import pairwise
from types import SimpleNamespace

import pytest

from loopy.motion.body import Pose
from loopy.motion.idle import IdleMotion
from loopy.motion.motion import Motion
from loopy.perception.attention import Candidate, Observation
from loopy.perception.puppy_tilt import PuppyTilt
from loopy.runtime.arguments import parser, validate_args


@pytest.mark.parametrize("yaw,explore,expected", [(0, 1., 0.), (12, 1., 3.6), (-24, .5, 3.6), (45, 1., 10.)])
def test_glances_scale_inward_and_never_accumulate(yaw, explore, expected):
    idle = IdleMotion(random.Random(41))
    pose = Pose(yaw=yaw, right=-30, left=12)
    headings = []
    for tick in range(1250):
        pose = idle.step(tick * .02, pose, explore=explore, can_glance=True, goal_clear=lambda p: True)
        headings.append(pose.yaw)
        assert pose.right - pose.left == pytest.approx(-42)
        assert abs(pose.body - idle.center) <= 4
    assert max(abs(angle - yaw) for angle in headings) == pytest.approx(expected, abs=.01)
    assert all(min(0, yaw) <= angle <= max(0, yaw) for angle in headings)
    assert all(abs(b - a) <= .3 for a, b in pairwise(headings))


def test_swivel_preserves_the_camera_heading_and_paired_sway_respects_both_stops():
    idle = IdleMotion(random.Random(1))
    pose = Pose(yaw=-17, pitch=-4, body=3., left=109, right=-108)
    samples = []
    for tick in range(4000):
        pose = idle.step(.02 * tick, pose, explore=1., can_glance=False,
                         goal_clear=lambda p: 2.3 <= p["body"] <= 4.8)
        samples.append(pose)
        assert (pose.yaw, pose.pitch) == (-17, -4)
        assert 2.3 <= pose.body <= 4.8
        assert pose.left - pose.right == pytest.approx(217.)
        assert abs(pose.left) <= 110 and abs(pose.right) <= 110
    assert max(p.body for p in samples) - min(p.body for p in samples) > 2.
    assert max(p.left for p in samples) - min(p.left for p in samples) > 2.


def test_writer_interrupts_glance_on_first_box_and_yields_all_axes_to_model():
    motion = Motion(initial=Pose(yaw=24, body=22, right=-28, left=8))
    idle = motion.idle_motion = IdleMotion(random.Random(42))
    policy = motion.body_policy = SimpleNamespace(
        can_follow_face=lambda now: True, sample=lambda now, hold: hold, ears_in_motion=lambda now: False,
        visual_yields=lambda now: False, exploration=1., pending_cue=None)
    for tick in range(120):
        now = tick * .02
        motion.observation = Observation(tick, now, ())
        motion.step(now, .02)
    assert idle.glance < -4
    old = motion.pose
    motion.observation = Observation(120, 2.4, (Candidate(.4, .3, .2, .3, .9, 24., 0.),))
    motion.step(2.4, .02)
    assert idle.glance == 0. and motion.pose.yaw == pytest.approx(old.yaw)
    policy.can_follow_face = lambda now: False
    learned = replace(motion.pose, body=motion.pose.body-.25, right=motion.pose.right+.3,
                      left=motion.pose.left-.2, yaw=motion.pose.yaw+.2)
    policy.sample = lambda now, hold: learned
    assert motion.step(2.42, .02) == learned
    assert not idle.status()["active"]


def test_idle_motion_enables_face_observation_for_gemma():
    args = parser().parse_args(["--mode", "simulator", "--body-controller", "gemma", "--body-idle-motion"])
    validate_args(args)
    assert args.body_face_follow and not args.no_face_tracking
    assert not parser().parse_args([]).body_idle_motion


def test_speech_pauses_idle_offsets_without_restarting_or_adding_them_twice():
    idle = IdleMotion(random.Random(15))
    base = Pose(body=6., yaw=-8., right=-24., left=4.)
    kwargs = dict(explore=1., can_glance=False, goal_clear=lambda p: True)
    idle.step(1., base, **kwargs)
    held = idle.step(2., base, **kwargs)
    assert (held.body, held.right) != (base.body, base.right)
    assert idle.pause(2., base) == held and not idle.status()["active"]
    assert idle.pause(5., held) == held
    assert idle.step(6., held, **kwargs) == held


def test_play_assist_unwinds_torso_under_a_jittering_face_and_leaves_small_corrections_alone():
    idle = IdleMotion(random.Random(9), responsive=True, assist=True)
    pose = Pose(yaw=-15., body=22., pitch=-12., z=.0035)
    path = [pose]
    for i in range(160):
        aim = replace(pose, yaw=-15. + .6 * (-1) ** (i // 4))
        pose = idle.assist_gaze(i / 50., .02, aim, pose, watching=True, empty=False)
        assert replace(pose, body=aim.body) == aim
        path.append(pose)
    assert abs(pose.body + 15.) < 2.
    assert idle.turns_completed == 1
    rates = [(b.body - a.body) * 50 for a, b in pairwise(path)]
    assert max(map(abs, rates)) <= 28.001
    assert max(abs(b - a) for a, b in pairwise(rates)) * 50 <= 85.001
    assert idle.assist_gaze(3.2, .02, pose, pose, watching=False, empty=False) == pose


def test_play_assist_lifts_a_low_gaze_only_after_sustained_empty_frames():
    idle = IdleMotion(assist=True)
    pose = Pose(pitch=7., yaw=12., body=4.)
    for i in range(200):
        pose = idle.assist_gaze(i / 50., .02, pose, pose, watching=False, empty=i > 30)
        if i < 59:
            assert pose.pitch == 7.
    assert pose.pitch == pytest.approx(-11., abs=.01)
    assert pose.yaw == 12. and pose.body == 4.


@pytest.mark.parametrize("heading,torso", [(0., 28.), (0., -28.), (30., -14.), (-30., 14.)])
def test_idle_unwinds_opposed_torso_and_neck_without_changing_heading(heading, torso):
    idle = IdleMotion(random.Random(31))
    pose = Pose(yaw=heading, body=torso)
    args = dict(explore=0., can_glance=False, goal_clear=lambda p: True)
    for t in range(2250):
        center = torso if idle.center is None else idle.center
        pose = idle.step(t / 50, pose, **args, can_balance=t >= 250)
        assert abs(idle.center - center) <= .04001
        if t < 250:
            assert idle.center == torso
        assert pose.yaw == heading
    assert abs(idle.center - heading / 2) < .3 * abs(torso - heading / 2)


@pytest.mark.parametrize("yaw,body,pitch", [(10., -18., -12.), (-12., 20., 4.)])
def test_face_alignment_waits_for_fresh_frames_and_restores_gaze(yaw, body, pitch):
    idle = IdleMotion(random.Random(9))
    origin = Pose(yaw=yaw, body=body, pitch=pitch, z=.004)
    command = origin
    args = dict(explore=0., can_glance=False, goal_clear=lambda p: True)
    path = []
    for i in range(475):
        now = i / 50
        exposure = 0. if now < 1. else (i // 5) / 10
        command = idle.step(now, origin, current=command, fixation=(yaw, pitch, exposure), **args)
        path.append(command)
        if i < 50:
            assert command.body == body
        if idle.turns_completed:
            break
    assert idle.turns_completed == 1
    assert command.body == pytest.approx(yaw)
    assert command.pitch == pytest.approx(pitch)
    assert all(p.yaw == yaw and abs(p.pitch - pitch) <= 2.001 for p in path)
    assert max(abs(b.body - a.body) for a, b in pairwise(path)) <= 12. / 50 + .001


@pytest.mark.parametrize("interrupt", ["step", "loss", "speech", "gesture"])
def test_writer_releases_torso_adjustment_to_new_evidence_or_owner(interrupt):
    motion = Motion(initial=Pose(yaw=4., body=-22., pitch=-3., z=.006))
    motion.idle_motion = IdleMotion(random.Random(43))
    policy = motion.body_policy = SimpleNamespace(
        can_follow_face=lambda now: True, sample=lambda now, hold: hold,
        visual_yields=lambda now: False, ears_in_motion=lambda now: False,
        exploration=0., pending_cue=None)
    face = Candidate(.4, .4, .15, .2, .9, 4., -3.)
    for tick in range(125):
        now = tick / 50
        if tick % 5 == 0:
            motion.observation = Observation(tick, now, (face,))
        motion.step(now, .02)
    assert motion.idle_motion.turn is not None
    before = motion.pose
    owned = replace(before, roll=before.roll + .3, body=before.body - .25)
    if interrupt == "step":
        motion.observation = Observation(125, 2.5, (replace(face, yaw=-7.),))
    elif interrupt == "loss":
        motion.observation = Observation(125, 2.5, ())
    elif interrupt == "speech":
        policy.visual_yields = lambda now: True
    else:
        policy.can_follow_face = lambda now: False
        policy.sample = lambda now, hold: owned
    motion.step(2.5, .02)
    assert motion.idle_motion.turn is None
    if interrupt == "gesture":
        assert motion.pose == owned
    else:
        assert abs(motion.pose.body - before.body) <= .041
    if interrupt == "step":
        for i in range(1, 35):
            now = 2.5 + i / 50
            motion.observation = Observation(125 + i, now, (replace(face, yaw=-7.),))
            motion.step(now, .02)
        assert motion.pose.yaw < before.yaw - 4.


def test_mirrored_puppy_tilt_takes_over_mid_turn_and_returns_to_level():
    origin = Pose(yaw=2., body=-20., pitch=-3., z=.008)
    motion = Motion(initial=origin)
    motion.idle_motion = IdleMotion(random.Random(3))
    motion.puppy_tilt = PuppyTilt("mirror")
    motion.body_policy = SimpleNamespace(
        can_follow_face=lambda now: True, sample=lambda now, hold: origin,
        visual_yields=lambda now: False, ears_in_motion=lambda now: False,
        exploration=0., pending_cue=None)
    face = Candidate(.4, .4, .2, .2, .9, origin.yaw, origin.pitch, tilt=0.)
    rows = []
    for tick in range(250):
        now = tick / 50
        if tick % 5 == 0:
            angle = 20. if 2. <= now <= 3.4 else 0.
            motion.observation = Observation(tick, now, (replace(face, tilt=angle),))
        pose = motion.step(now, .02)
        rows.append((pose, motion.idle_motion.turn is not None, motion.puppy_tilt.phase))
    assert rows[99][1]
    assert motion.puppy_tilt.responses == 1
    assert max(pose.roll for pose, _, _ in rows) > 8.
    assert all(not turning for pose, turning, phase in rows if phase == "tilted" and pose.roll > 1.)
    assert abs(rows[-1][0].roll) < .2


def test_play_explores_an_empty_centre_but_speech_keeps_the_camera_on_a_person():
    idle = IdleMotion(random.Random(2), responsive=True)
    pose = Pose(right=-10., left=10.)
    samples = [idle.step(.02 * tick, pose, explore=.45, can_glance=True, goal_clear=lambda _: True)
               for tick in range(1000)]
    assert min(p.yaw for p in samples) < -9. and max(p.yaw for p in samples) > 9.
    assert max(abs(p.body) for p in samples) > 4.
    idle.reset()
    poses = []
    for tick in range(350):
        pose = idle.step(tick * .02, pose, explore=.5, can_glance=False, speech=float(tick < 90),
                         goal_clear=lambda p: True)
        poses.append(pose)
    assert all((p.yaw, p.pitch) == (0., 0.) and abs(p.roll) <= 5.76 for p in poses)
    assert max(abs(p.roll) for p in poses) > 5.5
    assert max(p.right - p.left for p in poses) > 0
    assert poses[-1].roll == pytest.approx(0., abs=.01)
    assert poses[-1].right - poses[-1].left == pytest.approx(-20., abs=.01)


def test_speech_antennas_ease_in_without_losing_the_accent_or_reversing_roll():
    idle = IdleMotion(random.Random(4), responsive=True)
    base = Pose(right=-10., left=10.)
    poses = [idle.step(tick / 50, base, explore=0., can_glance=False, speech=float(25 <= tick < 200),
                       goal_clear=lambda _: True) for tick in range(260)]
    # Remove common sway using antenna separation. Check the initial frame,
    # the speed change around each syllable boundary and full expression.
    right = [(p.right - p.left + 20.) * 16 / 28 for p in poses]
    velocity = [(b-a)*50 for a, b in pairwise(right)]
    assert 0 < velocity[24] < 40.
    assert max(abs(b-a) for a, b in pairwise(velocity)) < 40.
    assert right[40] > 15. and abs(right[-1]) < .02
    assert min(p.roll for p in poses[45:200]) * max(p.roll for p in poses[45:200]) > 0.
