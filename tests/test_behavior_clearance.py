"""Visible reaction room at the recorded upward face target; no hardware I/O."""
from dataclasses import asdict, replace

import pytest

from loopy.motion.body import BodyState, Pose
from loopy.motion.motion import Motion
from loopy.perception.attention import Face


@pytest.mark.parametrize('assist', [False, True])
def test_face_follow_reserves_reaction_room_without_changing_deliberate_targets(assist):
    motion = Motion(track=True, reach_model='refined', body_assist=assist)
    motion.body.state = BodyState.AWAKE
    motion.pose = Pose(pitch=-15.23, yaw=11.17, body=9.15)
    motion.reach.reset(asdict(motion.pose), 100.)
    motion.reach.now = motion.now = 100.
    face = Face(11.17, -15.23, 100.)
    previous = motion._reachable_face(face)
    deliberate = motion._reachable_target(face.yaw, face.pitch, face.seen)
    motion.expression.behavior_controlled = True
    target = motion._reachable_face(face)
    assert target.pitch > previous.pitch + 2
    assert target.yaw == previous.yaw and target.seen == face.seen
    for roll, accent in ((-12., 0.), (0., 0.), (12., 0.), (0., -2.)):
        candidate = replace(motion.pose, roll=roll, pitch=target.pitch + accent, yaw=target.yaw)
        assert motion.reach.goal_clear(asdict(candidate))
    assert motion._reachable_target(face.yaw, face.pitch, face.seen) == deliberate


def test_neutral_face_follow_does_not_shift_and_disabled_behavior_keeps_old_target():
    motion = Motion(track=True, reach_model='refined')
    motion.reach.reset(asdict(Pose()), 100.)
    motion.now = motion.reach.now = 100.
    face = Face(0., 0., 100.)
    motion.expression.behavior_controlled = True
    assert motion._reachable_face(face) == face


def test_curiosity_moves_at_upward_follow_origin_and_returns():
    motion = Motion(track=False, reach_model='refined')
    motion.body.state = BodyState.AWAKE
    motion.expression.behavior_controlled = True
    motion.pose = Pose(pitch=-15.23, yaw=11.17, body=9.15)
    motion.reach.reset(asdict(motion.pose), 100.)
    motion.now = motion.reach.now = 100.
    face = motion._reachable_face(Face(11.17, -15.23, 100.))
    motion.pose = replace(motion.pose, pitch=face.pitch)
    motion.expression.current_pose = motion._authored_offsets()
    motion.reach.reset(asdict(motion.pose), 100.)
    motion.expression.ease.value = 0.
    origin = motion.pose
    assert motion.express('curiosity', effect=None).startswith('Queued')
    path = [motion.step(100 + i*.02, .02) for i in range(1, 151)]
    assert max(p.roll for p in path) - origin.roll >= 4.5
    assert abs(path[-1].roll-origin.roll) < .1
    assert all(motion.reach.escape_gap(asdict(p)) >= 3 - 1e-5 for p in path)
