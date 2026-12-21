from dataclasses import replace

import pytest

from loopy.motion.body import Pose
from loopy.perception.attention import Attention, Candidate, GazeFollower, Observation
from loopy.perception.face_movement import FaceMovement

FACE = Candidate(.4, .3, .2, .3, .95, 0., 0.)


def test_summary_and_distance_mirror_require_fresh_consistent_scale_in_both_axes():
    track = FaceMovement(mirror_distance=True)
    base = pose = Pose(x=.001, yaw=30.)
    for i in range(20):
        track.observe(FACE, i*.06)
    tall = replace(FACE, height=.39)
    for i in range(20, 30):
        track.observe(tall, i*.06)
    assert track.distance == 0
    close = replace(tall, yaw=9., width=.25)
    for _ in range(8):
        track.observe(close, 1.81)
    assert track.distance == 0
    notes = []
    for i in range(31, 67):
        if track.observe(close, i*.06):
            notes.append(track.note)
        pose = track.lean(i*.06, .04, pose, visible=True)
    assert any("left" in note for note in notes) and any("closer" in note for note in notes)
    assert .005 < pose.x - base.x < .007 and .002 < pose.y < .004
    for i in range(68, 116):
        track.observe(replace(FACE, yaw=-7., width=.15, height=.22), i*.06)
        pose = track.lean(i*.06, .04, pose, visible=True)
    assert track.distance == -1 and pose.x < base.x - .005
    for i in range(117, 172):
        pose = track.lean(i*.06, .04, pose, visible=False)
    assert pose == base
    track.observe(close, 20.)
    assert track.distance == 0 and track.note is None


def pursuit_delays(responsive, large=True):
    tracker = Attention(yaw_band=(2.6, 1.1), responsive=responsive)
    follower = GazeFollower(max_speed=28 if responsive else 18, responsive=responsive)
    yaw = 0.
    times = []
    for i in range(150):
        t = i*.02
        if i % 4 == 0:
            box = replace(FACE, yaw=(16. if large else 7.) if i >= 50 else 0.)
            observation = Observation(i+1, t, (box,))
        target = tracker.step(observation, t, can_correct=True)
        face = follower.step(target, .02, (yaw, 0.), (0., 0.), active=tracker.ready)
        if face and tracker.ready:
            yaw = face.yaw
        for degree in (1., 5.):
            if len(times) == (0 if degree == 1. else 1) and yaw >= degree:
                times.append(t - 1.)
    return times


@pytest.mark.parametrize("large", [True, False])
def test_faster_face_pursuit_reaches_one_and_five_degrees_sooner(large):
    old, new = pursuit_delays(False, large), pursuit_delays(True, large)
    assert len(old) == len(new) == 2
    assert all(a < b for a, b in zip(new, old, strict=True))
