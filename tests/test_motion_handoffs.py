"""Exclusive head admission with local recorded assets; no robot or provider."""

from types import SimpleNamespace

import numpy as np
import pytest
from reachy_mini.motion.recorded_move import RecordedMove
from reachy_mini.utils import create_head_pose

from loopy.motion.body import Pose
from loopy.motion.expression import FIELDS, HEAD_FIELDS, Offsets
from loopy.motion.motion import Motion
from loopy.motion.reach import pose_clear
from loopy.perception.attention import Candidate, GazeFollower, Observation
from loopy.runtime.runtime import Channel, Effect, Scope, Source

DT = .02
HEAD_BODY = (*HEAD_FIELDS, "body")


def advance(motion, ticks):
    return [motion.step(motion.now + DT, DT) for _ in range(ticks)]


def settled(**kwargs):
    motion = Motion(track=False, **kwargs)
    motion.expression.ease.value = 1
    motion.step(10, DT)
    advance(motion, 150)
    return motion


def recorded():
    frames = [{"head": create_head_pose(pitch=p, degrees=True).tolist(),
               "antennas": [0, 0], "body_yaw": 0} for p in (0, 5, 5)]
    return RecordedMove({"description": "local test clip", "time": [.1, .5, 1.3],
                         "set_target_data": frames})


def tracking(library):
    motion = Motion(libraries={"emotions": library})
    motion.expression.ease.value = 1
    for i in range(170):
        now = 10 + i * DT
        face = Candidate(.2, .1, .3, .4, 1, 0 if i < 150 else 30, 0)
        motion.observation = Observation(i, now, (face,))
        motion.step(now, DT)
    assert motion.vel.yaw == pytest.approx(18)
    return motion


@pytest.mark.parametrize("action", ["nod", "look_left", "center", "perk"])
def test_stationary_sulk_retires_before_accepted_head_action(action):
    motion = settled()
    motion.express("sulk")
    advance(motion, 250)
    assert motion.expression.head_is_still
    origin = motion.pose
    result = motion.express(action) if action == "perk" else motion.submit(action, 12)
    assert result.startswith(("Queued", "Pose"))
    path = advance(motion, 150)
    assert not motion.expression.sulk.active(motion.now)
    if action == "nod":
        # Sulk turns 25 deg while lowered. The worst-case envelope (reachy_reach) takes all of
        # its droop and holds its turn at the level edge (~19 deg), so a nod there has no room
        # left: the writer keeps the head where it is rather than reach the rim. On a straight
        # gaze the nod keeps its full depth (test_a_nod_on_a_straight_gaze_keeps_its_full_depth).
        assert all(pose_clear(p.roll, p.pitch, p.yaw, p.body, p.x, p.y, p.z) for p in path)
        assert max(p.pitch for p in path) - min(p.pitch for p in path) < .2
        assert path[-1].pitch == pytest.approx(origin.pitch)
    elif action == "look_left":
        assert origin.yaw > 15 and min(p.yaw for p in path) == pytest.approx(12, abs=.5)  # sulk's turn gives way
    elif action == "center":
        assert all(abs(getattr(path[-1], f)) < 1e-9 for f in HEAD_BODY)
    else:
        assert path[-1].pitch == pytest.approx(-12)


def test_a_nod_on_a_straight_gaze_keeps_its_full_depth():
    motion = settled()
    origin = motion.pose
    assert motion.submit("nod", 12).startswith("Queued")
    path = advance(motion, 150)
    assert max(p.pitch for p in path) - min(p.pitch for p in path) > 11.8
    assert path[-1].pitch == pytest.approx(origin.pitch)


@pytest.mark.parametrize("failure", ["unloaded", "missing", "invalid", "unknown"])
def test_rejected_recorded_request_preserves_active_gesture_and_speech(failure):
    motion = settled()
    motion.expression.hear_playback(np.full(4800, .1), motion.now + 5)
    samples = tuple(motion.expression.prosody.samples)
    voiced = tuple(motion.expression.env._voiced)
    motion.submit("nod", 12)
    advance(motion, 20)
    beat = motion.expression.beats.beat
    assert beat is not None and abs(motion.vel.pitch) > 1
    if failure == "missing":
        def missing(_name):
            raise KeyError("missing local asset")
        motion.libraries["emotions"] = SimpleNamespace(get=missing)
    elif failure == "invalid":
        motion.libraries["emotions"] = SimpleNamespace(get=lambda _name: object())
    result = motion.express("not-a-move" if failure == "unknown" else "happy")
    assert not result.startswith("Queued")
    assert motion.expression.beats.beat is beat
    assert not motion._braking and motion._pending_head is None and motion.take is None
    assert tuple(motion.expression.prosody.samples) == samples
    assert tuple(motion.expression.env._voiced) == voiced


def test_missing_recorded_request_does_not_replace_valid_pending_head_request():
    motion = settled()
    motion.submit("nod", 12)
    advance(motion, 20)
    motion.express("perk")
    pending = motion._pending_head
    assert pending is not None and motion._braking
    assert motion.express("happy") == "Move library is not loaded."
    assert motion._pending_head is pending
    advance(motion, 150)
    assert motion.pose.pitch == pytest.approx(-12)


def test_recorded_request_brakes_then_plays_full_relative_path_and_holds_end():
    clip = recorded()
    loads = []

    def load(name):
        loads.append(name)
        return clip

    motion = tracking(SimpleNamespace(get=load))
    requested_at = motion.now
    assert motion.express("happy").startswith("Queued")
    assert motion._braking and motion.take is None
    pending = motion._pending_head
    assert pending.recorded is not None
    speed = motion.vel.yaw
    for _ in range(50):
        advance(motion, 1)
        assert -1e-9 <= motion.vel.yaw <= speed + 1e-9
        assert abs(motion.vel.yaw - speed) / DT <= 60.001
        speed = motion.vel.yaw
        if motion.take is not None:
            break
    take = motion.take
    assert take is not None and take.move is pending.recorded.move
    assert not hasattr(pending.recorded, "start")
    assert len(loads) == 1  # Playback does not reload or randomly select a new clip.
    assert take.start == motion.now and take.start > requested_at + .25
    assert motion.vel.yaw == pytest.approx(0)
    origin = motion.pose
    duration = clip.timestamps[-1] - clip.timestamps[0]
    for _ in range(100):
        advance(motion, 1)
        assert motion.pose.yaw == pytest.approx(origin.yaw)
        if motion.take is None:
            break
        expected = Offsets(*(getattr(origin, f) for f in FIELDS)) + take.offsets(motion.now)
        for field in HEAD_BODY:
            assert getattr(motion.pose, field) == pytest.approx(getattr(expected, field))
    assert motion.take is None
    assert duration <= motion.now - take.start < duration + DT + 1e-9
    advance(motion, 50)
    assert motion.pose.pitch == pytest.approx(origin.pitch + 5, abs=1e-4)
    assert motion.pose.yaw == pytest.approx(origin.yaw)


def test_recorded_entry_anchors_nonzero_settled_head_and_body():
    initial = Pose(roll=8, pitch=2, yaw=18, body=12, x=-.004)  # settled away from neutral, clear of the shell
    clip = recorded()
    motion = Motion(initial=initial, track=False,
                    libraries={"emotions": SimpleNamespace(get=lambda _name: clip)})
    motion.expression.ease.value = 1
    motion.expression.hold_offsets(Offsets(*(getattr(initial, f) for f in FIELDS)), 10)
    motion.step(10, DT)
    advance(motion, 150)
    origin = motion.pose
    assert motion.express("happy").startswith("Queued")
    assert not motion._braking and motion.take is not None
    first = motion.step(motion.now, DT)
    assert first == origin
    advance(motion, 100)
    assert motion.pose.pitch == pytest.approx(origin.pitch + 5, abs=1e-4)
    for field in HEAD_BODY:
        if field != "pitch":
            assert getattr(motion.pose, field) == pytest.approx(getattr(origin, field))


def test_revoked_pending_recorded_request_cannot_start_after_braking():
    motion = tracking(SimpleNamespace(get=lambda _name: recorded()))
    allowed = {"recording"}
    motion.effect_permitted = lambda effect: effect is None or effect.id in allowed
    effect = Effect("recording", Scope(1, 0), Source.PRIMARY, Channel.MOTION, "happy", 100)
    motion.express("happy", effect=effect)
    assert motion._pending_head.recorded is not None
    allowed.clear()
    motion.revoke_invalid_effects()
    assert motion._pending_head is None
    for _ in range(100):
        advance(motion, 1)
        assert motion.take is None


# ----- an admitted embodied (ER) look supersedes local face tracking -----------


def er_look(ident="er-look"):
    return Effect(ident, Scope(1, 0), Source.EMBODIED, Channel.MOTION, "look_at", 1e9)


def follow(motion, ticks, face_yaw, *, speech_at=None):
    """Fresh detections of one face every 0.1 s; optional user speech onset."""
    poses = []
    for _ in range(ticks):
        now = motion.now + DT
        if round(now / DT) % 5 == 0:
            motion.observation = Observation(round(now * 1000), now,
                                             (Candidate(.4, .3, .2, .3, .9, face_yaw, 2),))
        if speech_at is not None and speech_at <= now < speech_at + DT:
            motion.expression.hear_mic(now, .2)  # listening onset, as on the robot
        poses.append(motion.step(now, DT))
    return poses


def tracking_face(face_yaw=10.0):
    motion = Motion(sway=False)
    motion.gaze_follower = GazeFollower(max_speed=24)  # the attended trial's speed
    motion.expression.ease.value = 1
    permitted = set()
    motion.effect_permitted = lambda effect: effect is None or effect.id in permitted
    motion.step(10, DT)
    follow(motion, 200, face_yaw)
    assert motion.gaze_follower.active
    assert motion.pose.yaw == pytest.approx(face_yaw, abs=2.5)
    return motion, permitted


def admit(motion, permitted, yaw=-25, pitch=-6, ttl=3):
    effect = er_look()
    permitted.add(effect.id)
    assert motion.look_at(yaw, pitch, effect=effect, ttl=ttl) == "Queued look_at."
    for _ in range(100):  # a moving head brakes first; the lease starts on application
        follow(motion, 1, 10)
        if motion.embodied_gaze():
            return effect, motion.now
    raise AssertionError("embodied look was never applied")


def test_embodied_look_holds_through_its_lease_against_tracking_and_listening():
    motion, permitted = tracking_face(10)
    _effect, applied = admit(motion, permitted)
    end = applied + 3 + Motion.EMBODIED_SETTLE_S
    assert motion._embodied_gaze[1] == pytest.approx(end)
    assert motion.expression._look.pinned
    # The person keeps talking: listening onset releases ordinary looks, not this one.
    poses = follow(motion, round((end - applied) / DT) - 1, 10, speech_at=applied + 1.2)
    held = [p for i, p in enumerate(poses, 1) if applied + i * DT >= applied + .6]
    assert held and all(p.yaw == pytest.approx(-25) and p.pitch == pytest.approx(-6) for p in held)
    assert motion.embodied_gaze() and not motion.gaze_follower.active
    assert motion.expression.env.user_voiced_at > applied  # the onset did happen


def test_tracking_resumes_after_the_embodied_lease_without_a_snap():
    motion, permitted = tracking_face(10)
    _effect, _applied = admit(motion, permitted)
    follow(motion, round((3 + Motion.EMBODIED_SETTLE_S) / DT) + 1, 10)
    assert not motion.embodied_gaze() and motion.expression._look is None
    assert motion.pose.yaw == pytest.approx(-25)
    poses = follow(motion, 250, 10)
    yaws = np.array([-25.0] + [p.yaw for p in poses])
    speed = np.diff(yaws) / DT
    assert max(abs(speed)) <= 24.01  # the follower's own bounded pursuit
    assert max(abs(np.diff(speed) / DT)) <= 60.01
    assert motion.gaze_follower.active
    assert yaws[-1] == pytest.approx(10, abs=2.5)


def test_revoked_embodied_look_hands_gaze_back_like_any_look_and_tracking_resumes():
    motion, permitted = tracking_face(10)
    _effect, _applied = admit(motion, permitted)
    follow(motion, 60, 10)
    assert motion.embodied_gaze() and motion.pose.yaw == pytest.approx(-25)
    permitted.clear()  # ER cancelled the call, or PRIMARY took the gaze
    motion.revoke_invalid_effects()
    assert not motion.embodied_gaze()
    assert not motion.expression._look.pinned  # the release's eased return to the person
    poses = follow(motion, 250, 10)
    assert motion.gaze_follower.active
    assert poses[-1].yaw == pytest.approx(10, abs=2.5)


def test_a_look_without_an_embodied_owner_is_still_a_glance_that_yields_to_listening():
    motion, _permitted = tracking_face(10)
    assert motion.look_at(-25, -6, effect=None, ttl=3) == "Queued look_at."
    follow(motion, 40, 10)
    assert not motion.embodied_gaze() and not motion.expression._look.pinned
    motion.expression.hear_mic(motion.now, .2)
    assert motion.expression._look.return_to is None  # released: returning now


@pytest.mark.parametrize("name", ["torso_twist", "little_giant", "level_up"])
def test_bundled_dance_uses_writer_and_returns(name):
    from loopy.motion.moves import bundled_dances

    motion = settled(libraries={"pollen_dance": bundled_dances()})
    start = motion.pose
    assert motion.express(name) == f"Queued {name}."
    path = advance(motion, 265)
    assert motion.take is None
    assert np.ptp([p.roll for p in path]) > 14
    if name == "torso_twist":
        assert np.ptp([p.body for p in path]) > 30
    assert path[-1].body == pytest.approx(start.body, abs=1)
    assert all(pose_clear(p.roll, p.pitch, p.yaw, p.body, p.x, p.y, p.z) for p in path)
