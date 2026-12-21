"""Offline attention replays through the real composer; no camera or robot."""

import asyncio
import sys
from pathlib import Path
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.motion.body import BodyState
from loopy.motion.expression import Expression, LookAway
from loopy.motion.motion import FaceTracker, Motion
from loopy.motion.reach import pose_clear
from loopy.perception.attention import (
    Attention,
    Candidate,
    Face,
    FaceDetector,
    GazeFollower,
    Observation,
    Visibility,
)


def candidate(x=0.3, *, yaw=12, pitch=4, width=0.2):
    return Candidate(x, 0.3, width, 0.3, 0.9, yaw, pitch)


def observe(attention, sequence, now, candidates, *, can_correct=True):
    return attention.step(
        Observation(sequence, now, tuple(candidates)), now, can_correct=can_correct
    )


def test_play_ignores_small_shifts_but_follows_persistent_drift_and_real_turns():
    a = Attention(responsive=True, conversational=True)
    for i, yaw in enumerate([0, 0, 0, 0, 4, 4, 4, -4, -4, -4, 7, 0, 8, 8, 8, 8, 20, 20]):
        observe(a, i + 1, 100. + i * .1, [candidate(yaw=yaw)])
        if i < 3:
            assert a.face is None
        elif i <= 13:
            assert a.face.yaw == 0
        elif i == 15:
            assert a.face.yaw == pytest.approx(5.75)
    assert a.face.yaw == pytest.approx(17.75)


def test_high_face_fixation_survives_a_short_exit_and_releases_competing_attention():
    a = Attention(responsive=True)
    high = Candidate(.4, .20, .20, .24, .95, 2., -14.)

    def update(n, t, faces):
        obs = Observation(n, t, faces)
        a.step(obs, t, can_correct=True)
        return obs

    update(0, 0., (high,))
    seen = update(1, .2, (high,))
    assert a.reacquiring_upper_face(seen, .2)
    lost = update(2, .4, ())
    assert a.upper_face_target(lost, .4) == Face(2., -14., .2)
    assert a.upper_face_target(lost, 1.06) is None
    for i in range(3, 25):
        seen = update(i, .1*i+.2, (high,))
    assert a.upper_face_target(seen, seen.received_at) is not None
    assert not a.reacquiring_upper_face(seen, seen.received_at)
    other = update(25, 2.7, (high, candidate(x=.7)))
    assert a.upper_face_target(other, 2.7) is None
    centered = update(26, 2.8, (candidate(x=.4),))
    assert a.upper_face_target(centered, 2.8) is None


@pytest.mark.parametrize("x,width,pitch,accepted", [
    (.4, .15, -10., True), (.52, .15, -10., False),
    (.4, .09, -10., False), (.4, .15, 1., False),
])
def test_quick_stand_keeps_the_single_associated_face(x, width, pitch, accepted):
    a = Attention(responsive=True)
    seated = Candidate(.4, .4, .15, .2, .9, 0., 0.)
    for n in range(3):
        observe(a, n, n/10, [seated])
    rising = Candidate(x, .24, width, .2, .9, 0., pitch)
    observe(a, 3, .3, [rising])
    assert (a.visibility == Visibility.VISIBLE) == accepted


def test_target_continuity_ignores_larger_neighbor_then_adopts_after_loss_and_dwell():
    attention = Attention()
    a, b = candidate(), candidate(0.7, yaw=-25, width=0.25)
    for i in range(6):
        observe(attention, i, i * 0.1, [a])
    assert attention.face.yaw == 12
    for i in range(6, 16):
        observe(attention, i, i * 0.1, [b, a])
        assert attention.face.yaw == 12
    observe(attention, 16, 1.6, [b])
    assert attention.visibility == Visibility.MISSING
    assert attention.face.yaw == 12
    for i in range(17, 33):
        observe(attention, i, i * 0.1, [b])
    assert attention.visibility == Visibility.VISIBLE
    assert attention.face.yaw < 0


def test_stale_or_repeated_observations_cannot_keep_a_face_visible():
    attention = Attention()
    for i in range(6):
        observe(attention, i, i * 0.1, [candidate()])
    frozen = Observation(5, 0.5, (candidate(),))
    attention.step(frozen, 1.1, can_correct=True)
    assert attention.visibility == Visibility.MISSING
    assert attention.step(frozen, 2, can_correct=True) is None
    assert attention.visibility == Visibility.ABSENT
    assert (
        attention.step(
            Observation(2, 0.2, (candidate(yaw=-40),)), 2.1, can_correct=True
        )
        is None
    )


def test_authored_motion_holds_gaze_until_settled_and_a_fresh_frame_arrives():
    attention = Attention()
    for i in range(6):
        observe(attention, i, i * 0.1, [candidate()])
    for i in range(6, 16):
        observe(attention, i, i * 0.1, [candidate(yaw=-20)], can_correct=False)
        assert attention.face.yaw == 12
    previous = Observation(15, 1.5, (candidate(yaw=-20),))
    attention.step(previous, 1.6, can_correct=True)
    attention.step(previous, 1.8, can_correct=True)
    assert attention.face.yaw == 12  # even a reused frame received before settling
    observe(attention, 16, 1.9, [candidate(yaw=-20)])
    assert attention.face.yaw < 12


def test_face_misses_and_reacquisition_never_reset_conversation_ease():
    motion = Motion(sway=False)
    motion.expression.ease.value = 0.85
    for i in range(250):
        now = 10 + i * 0.02
        if i % 5 == 0:
            faces = () if 60 <= i < 140 else (candidate(),)
            motion.observation = Observation(i, now, faces)
        motion.step(now, 0.02)
        assert motion.expression.ease.value == 0.85
    assert motion.attention.visibility == Visibility.VISIBLE


def test_comfort_zone_ignores_small_face_motion_then_follows_sustained_drift():
    attention = Attention()
    for i in range(6):
        observe(attention, i, i * .1, [candidate(yaw=0, pitch=0)])
    for i in range(6, 26):
        observe(attention, i, i * .1, [candidate(yaw=(-1)**i * 3, pitch=(-1)**i)])
        assert (attention.face.yaw, attention.face.pitch) == (0, 0)
    for i in range(4):
        observe(attention, 26 + i, 2.6 + i / 15, [candidate(yaw=5, pitch=0)])
        if i < 3:
            assert attention.face.yaw == 0
    assert attention.face.yaw == 3  # Two degrees of off-center space retained.
    for i in range(30, 40):
        observe(attention, i, 3 + (i - 30) * .1, [candidate(yaw=5 + (-1)**i, pitch=0)])
        assert attention.face.yaw == 3
    observe(attention, 40, 4.2, [candidate(yaw=20, pitch=0)])
    assert attention.face.yaw == 18  # Large shifts bypass the extra dwell.


def test_single_frame_drift_cannot_mature_while_reused_or_after_a_gesture():
    attention = Attention()
    for i in range(6):
        observe(attention, i, i * .1, [candidate(yaw=0, pitch=0)])
    outlier = Observation(6, .6, (candidate(yaw=6, pitch=0),))
    for now in (.6, .7, .8, .9):
        attention.step(outlier, now, can_correct=True)
        assert attention.face.yaw == 0
    observe(attention, 7, 1.0, [candidate(yaw=0, pitch=0)])
    observe(attention, 8, 1.1, [candidate(yaw=6, pitch=0)], can_correct=False)
    observe(attention, 9, 1.2, [candidate(yaw=6, pitch=0)])
    assert attention.face.yaw == 0


def test_visibility_remains_honest_during_look_without_adopting_a_neighbor():
    attention = Attention()
    for i in range(6):
        observe(attention, i, i * 0.1, [candidate()])
    for i in range(6, 25):
        observe(attention, i, i * 0.1, [candidate(0.7, yaw=-30)], can_correct=False)
    assert attention.visibility == Visibility.ABSENT
    assert attention.face is None
    assert attention.selected.x == 0.3


def test_calibrated_gaze_is_not_scaled_by_familiarity_or_expressiveness():
    for ease in (0.0, 0.2, 1.0):
        expr = Expression(sway=False, expressiveness=0.5)
        expr.ease.value = ease
        expr.compose(1, .02)
        expr.compose(3, .02)  # Command the authored endpoint.
        expr.compose(3.02, .02)  # Observe settlement before attention takes over.
        result = expr.compose(5, 0.02, Face(-20, 6, 5))
        assert result.yaw == pytest.approx(-20)
        assert abs(result.pitch - 6) < 1


def test_explicit_look_expires_and_returns_without_disabling_tracking():
    motion = Motion(sway=False)
    motion.expression.ease.value = 1
    for i in range(100):
        now = 10 + i * 0.02
        motion.face = Face(-12, 3, now)
        motion.step(now, 0.02)
    motion.submit("look_left", 20)
    yaw = []
    for i in range(200):
        now = 12 + i * 0.02
        # The camera loses the person during the aside.
        motion.face = None if 15 <= i < 120 else Face(-12, 3, now)
        yaw.append(motion.step(now, 0.02).yaw)
    assert max(yaw) > 17
    assert yaw[-1] == pytest.approx(-12, abs=0.2)
    assert motion.tracking and motion.expression.tracking
    assert not motion.expression.look_override and motion.expression._look is None


def test_interruption_returns_once_and_does_not_resume_the_look():
    motion = Motion(sway=False)
    motion.expression.ease.value = 1
    for i in range(150):
        now = 7 + i * .02
        motion.face = Face(-10, 0, now)
        motion.step(now, .02)
    motion.submit("look_left", 22)
    for i in range(60):
        motion.step(10.02 + i * 0.02, 0.02)
    assert motion.pose.yaw > 18
    motion.expression.note_user_text(11.3, "Actually")
    returning = motion.expression._look
    motion.expression.note_user_text(11.35, " wait")
    assert motion.expression._look is returning
    assert not motion.expression.look_override
    for i in range(150):
        motion.step(11.4 + i * 0.02, 0.02)
    assert motion.pose.yaw == pytest.approx(-10, abs=0.2)
    assert motion.expression._look is None


def test_sleep_cancels_the_look_and_a_face_cannot_pull_the_body_out():
    motion = Motion(sway=False)
    motion.step(10, 0.02)
    motion.submit("look_left", 20)
    motion.step(10.1, 0.02)
    assert motion.expression._look is not None
    motion.wind_down()
    assert motion.expression._look is None
    for i in range(2000):
        now = 10.12 + i * 0.02
        motion.observation = Observation(i, now, (candidate(yaw=40),))
        motion.step(now, 0.02)
    assert motion.body.state == BodyState.ASLEEP
    assert motion.pose == motion.body.snapshot.baseline
    motion.wake_body()
    for i in range(2000):
        motion.step(50.12 + i * 0.02, 0.02)
    assert motion.body.state == BodyState.AWAKE
    assert motion.expression._look is None


def test_look_handoff_starts_at_current_position_and_velocity():
    look = LookAway(1, (8, 3), (-12, -4), (0, 0), velocity=(5, -2))
    assert look.angles(1) == (8, 3)
    dt = 1e-5
    velocity = tuple(
        (b - a) / dt for a, b in zip(look.angles(1), look.angles(1 + dt), strict=True)
    )
    assert velocity == pytest.approx((5, -2), abs=0.01)
    assert look.angles(look.end) == (0, 0)


def replay_automatic_looks(seed):
    expr = Expression(sway=False)
    expr.ease.value = 1
    expr.rng = Random(seed)
    selected = []
    for turn in range(12):
        start = 10 + turn * 15
        expr.compose(start, 0.02, Face(0, 0, start))
        expr.env.note_voiced(start + 1.6, 3)
        expr.compose(start + 0.5, 0.02, Face(0, 0, start + 0.5))
        assert expr._look is None  # queued audio is not an audible beat
        expr.compose(start + 1.7, 0.02, Face(0, 0, start + 1.7))
        selected.append(expr._last_look_variant if expr._look else None)
        for i in range(300):
            now = start + 1.72 + i * 0.02
            expr.compose(now, 0.02, Face(0, 0, now))
    return selected


def test_automatic_look_variation_is_audible_seeded_and_includes_stillness():
    variants = replay_automatic_looks(7)
    assert variants == replay_automatic_looks(7)
    assert None in variants
    moved = [v for v in variants if v is not None]
    assert len(set(moved)) >= 2
    assert all(a != b for a, b in zip(moved, moved[1:], strict=False))


def test_nod_remains_visible_and_detector_corrections_wait_for_it_to_finish():
    motion = Motion(sway=False)
    motion.expression.ease.value = 1
    for i in range(150):
        now = 10 + i * 0.02
        # Straight ahead: a 12 deg nod fits the shell envelope there (it shrinks with the turn).
        motion.observation = Observation(i, now, (candidate(yaw=0, pitch=0),))
        motion.step(now, 0.02)
    baseline = motion.face
    motion.submit("nod", 12)
    pitches = []
    for i in range(200):
        now = 13 + i * 0.02
        motion.observation = Observation(150 + i, now, (candidate(yaw=-20),))
        pose = motion.step(now, 0.02)
        if i < 60:
            assert motion.face.yaw == baseline.yaw
            pitches.append(pose.pitch)
    assert max(pitches) - min(pitches) > 10
    assert motion.face.yaw < 0


@pytest.mark.parametrize("sway", [False, True])
def test_requested_nod_excludes_tracking_mood_and_speech_on_every_axis(sway):
    from math import sin

    from loopy.motion.expression import HEAD_FIELDS, Offsets, SpeechSample

    quiet, busy = Motion(sway=sway), Motion(sway=sway)
    for motion in (quiet, busy):
        motion.expression.ease.value = 1
        feed_attention(motion, 10, 3, [candidate(yaw=2, pitch=0)])  # where a full nod fits the envelope
        motion.submit("nod", 12)
    origin = busy.pose
    pitches = []
    for i in range(65):
        now = 13 + i * .02
        sway = 2 * sin(i * .9)
        expr = busy.expression
        expr.prosody.samples.append(
            SpeechSample(now, Offsets(roll=sway, pitch=sway, yaw=sway, z=.001), 1, onset=True))
        expr.mood.mirror("happy", 1)
        busy.observation = Observation(15000 + i, now, (candidate(yaw=-20, pitch=-15),))
        base, moved = (m.step(now, .02) for m in (quiet, busy))
        for field in (*HEAD_FIELDS, "body"):
            assert getattr(moved, field) == pytest.approx(getattr(base, field), abs=1e-8)
        assert moved.yaw == origin.yaw
        assert moved.roll == origin.roll
        pitches.append(moved.pitch)
    assert max(pitches) - min(pitches) > 11.9
    delta = np.diff(pitches)
    delta = delta[abs(delta) > 1e-9]  # Ignore the equal samples either side of the peak.
    assert sum(a * b < 0 for a, b in zip(delta, delta[1:], strict=False)) == 1


def test_default_quiet_head_is_still_with_or_without_scheduled_speech():
    from loopy.motion.expression import HEAD_FIELDS, Offsets, SpeechSample

    motion = Motion(track=False)
    motion.expression.ease.value = 1
    for i in range(150):
        motion.step(10 + i * .02, .02)
    origin = motion.pose
    for i in range(500):
        now = 13 + i * .02
        if i < 200:
            motion.expression.env.note_voiced(now, .02)
            motion.expression.prosody.samples.append(
                SpeechSample(now, Offsets(roll=2, pitch=-2, yaw=2, z=.002), .8, onset=True))
            pose = motion.step(now, .02)
        for field in (*HEAD_FIELDS, "body"):
            assert getattr(pose, field) == getattr(origin, field)


def test_after_nod_waits_for_post_settle_frame_before_resuming_tracking():
    motion = Motion()
    motion.expression.ease.value = 1
    feed_attention(motion, 10, 3, [candidate(yaw=10, pitch=3)])
    motion.submit("nod", 12)
    for i in range(65):
        now = 13 + i * .02
        motion.observation = Observation(15000 + i, now, (candidate(yaw=-20),))
        motion.step(now, .02)
    origin = motion.pose
    # This last frame arrived during the nod. Reusing it must not restart gaze.
    for i in range(1, 21):
        pose = motion.step(now + i * .02, .02)
        assert pose.yaw == origin.yaw
        assert not motion.gaze_follower.active
    poses = feed_attention(motion, 14.72, 4, [candidate(yaw=-20)])
    assert poses[-1].yaw < -15


def test_scheduled_speech_does_not_suspend_tracking_for_the_whole_reply():
    motion = Motion()
    motion.expression.ease.value = 1
    for i in range(750):
        now = 10 + i * 0.02
        pcm = (
            0.25 * np.sin(2 * np.pi * 220 * (np.arange(480) / 24000 + i * 0.02))
        ).astype(np.float32)
        motion.expression.hear_playback(pcm, now + 1.6)
        if i % 5 == 0:
            motion.observation = Observation(
                i, now, (candidate(yaw=15 if i < 350 else -15),)
            )
        motion.step(now, 0.02)
    assert motion.expression.env.is_speaking(now)
    assert motion.face is not None and motion.face.yaw < -10


@pytest.mark.parametrize("delay_frames", [5, 8, 15])
def test_noisy_delayed_camera_pursuit_has_bounded_speed_and_acceleration(delay_frames):
    motion = Motion(sway=False)
    motion.expression.ease.value = 1
    yaws = []
    for i in range(450):
        now = 10 + i * 0.02
        if i % 5 == 0:
            # Model a delayed ray combined with today's pose, as the
            # SDK cannot correlate exposure pose. Add +/-1 degree box noise.
            old_pose = yaws[-delay_frames] if len(yaws) >= delay_frames else 0
            target = 18 if i >= 100 else 0
            estimate = target + motion.pose.yaw - old_pose + (-1 if i % 10 else 1)
            motion.observation = Observation(i, now, (candidate(yaw=estimate),))
        yaws.append(motion.step(now, 0.02).yaw)
    speed = np.diff(yaws) / 0.02
    acceleration = np.diff(speed) / 0.02
    assert max(abs(speed)) <= 18.01
    assert max(abs(acceleration)) <= 60.01
    assert yaws[210] > 15  # follow a head turn promptly despite camera delay
    assert yaws[-1] == pytest.approx(18, abs=2)
    assert np.ptp(yaws[-100:]) < 1


def test_faster_tracking_trial_keeps_acceleration_bound_and_stays_engaged():
    motion = Motion(sway=False)
    motion.expression.ease.value = 1
    motion.gaze_follower = GazeFollower(max_speed=24)
    yaws = []
    for i in range(200):
        now = 10 + i * .02
        if i % 5 == 0:
            motion.observation = Observation(i, now, (candidate(yaw=17, pitch=0),))  # inside the level reach
        yaws.append(motion.step(now, .02).yaw)
    speed = np.diff(yaws)/.02
    assert 20 < max(speed) <= 24.01
    assert max(abs(np.diff(speed)/.02)) <= 60.01
    assert yaws[-1] == pytest.approx(17, abs=2)


def feed_attention(motion, start, duration, faces):
    poses = []
    for i in range(round(duration / 0.02)):
        now = start + i * 0.02
        if i % 5 == 0:
            motion.observation = Observation(round(now * 1000), now, tuple(faces))
        poses.append(motion.step(now, 0.02))
    return poses


def test_reacquired_target_blends_from_current_pose_instead_of_snapping():
    motion = Motion(sway=False)
    motion.expression.ease.value = 1
    feed_attention(motion, 10, 3, [candidate(0.4, yaw=0)])
    feed_attention(motion, 13, 2, [])  # centered loss supplies no scan direction
    poses = feed_attention(motion, 15, 5, [candidate(0.4, yaw=-20)])
    velocities = np.diff([p.yaw for p in poses]) / 0.02
    assert max(abs(velocities)) <= 18.01
    assert max(abs(np.diff(velocities) / 0.02)) <= 60.01
    assert poses[-1].yaw == pytest.approx(-20, abs=1)


def test_loss_glance_waits_returns_once_and_only_rearms_after_stable_face():
    motion = Motion(sway=False)
    motion.expression.ease.value = 1
    feed_attention(motion, 10, 3, [candidate(yaw=0)])
    feed_attention(motion, 13, 1.0, [])
    assert not motion.expression.searching
    feed_attention(motion, 14, 0.3, [])
    assert motion.expression.searching
    glance = motion.expression._look
    assert glance.target[0] - glance.origin[0] == pytest.approx(14)
    poses = feed_attention(motion, 14.3, 8, [])
    assert max(p.yaw for p in poses) > 13
    assert poses[-1].yaw == pytest.approx(glance.origin[0], abs=0.1)
    assert max(abs(p.body) for p in poses) == 0
    assert motion.expression._look is None
    # A single-frame false detection must not cause another bid.
    feed_attention(motion, 22.3, 0.1, [candidate(yaw=0)])
    poses = feed_attention(motion, 22.4, 4, [])
    assert max(abs(p.yaw - glance.origin[0]) for p in poses) < 0.1
    feed_attention(motion, 26.4, 2, [candidate(yaw=0)])
    feed_attention(motion, 28.4, 1.4, [])
    assert motion.expression.searching


def test_face_found_during_scan_brakes_then_tracks_new_position():
    motion = Motion(sway=False)
    motion.expression.ease.value = 1
    feed_attention(motion, 10, 3, [candidate(yaw=0)])
    feed_attention(motion, 13, 1.7, [])
    assert motion.expression.searching
    old_end = motion.expression._look.end
    # Different image location after camera motion: stable candidate dwell,
    # without admitting its uncorrelated gaze angles while scanning.
    feed_attention(motion, 14.7, 0.4, [candidate(0.7, yaw=-12)])
    assert not motion.expression.searching
    assert motion.expression._look.end < old_end
    poses = feed_attention(motion, 15.1, 5, [candidate(0.7, yaw=-12)])
    assert poses[-1].yaw == pytest.approx(-12, abs=1)
    assert motion.expression._look is None


@pytest.mark.parametrize("blocked", ["look", "sleep", "disabled", "stale", "tracking"])
def test_search_cannot_follow_authored_look_or_bypass_tracking_gates(blocked):
    motion = Motion(sway=False)
    motion.expression.ease.value = 1
    feed_attention(motion, 10, 3, [candidate(yaw=0)])
    if blocked == "look":
        motion.submit("look_left", 20)
    elif blocked == "sleep":
        motion.wind_down()
    elif blocked == "disabled":
        motion.enabled = False
    elif blocked == "tracking":
        motion.tracking = False
    for i in range(400):
        now = 13 + i * 0.02
        if blocked != "stale" and i % 5 == 0:
            motion.observation = Observation(round(now * 1000), now, ())
        motion.step(now, 0.02)
        assert not motion.expression.searching


@pytest.mark.parametrize("interrupt", ["speech", "sleep", "look"])
def test_active_search_yields_to_interruption_and_does_not_restart(interrupt):
    motion = Motion(sway=False)
    motion.expression.ease.value = 1
    feed_attention(motion, 10, 3, [candidate(yaw=0)])
    feed_attention(motion, 13, 1.5, [])
    assert motion.expression.searching
    if interrupt == "speech":
        motion.expression.note_user_text(14.5, "wait")
    elif interrupt == "sleep":
        motion.wind_down()
    else:
        motion.submit("look_right", 15)
    feed_attention(motion, 14.5, 5, [])
    assert not motion.expression.searching


@pytest.mark.asyncio
async def test_missing_eyes_use_upper_face_without_accumulating_pitch_offset():
    class Detector:
        SIZE = (320, 240)

        async def detect(self, frame, received_at):
            return [[80, 50, 80, 90, 0.9]]

    class Robot:
        def look_at_image(self, u, v, *, perform_movement):
            assert (u, v) == pytest.approx((120, 86.))
            assert not perform_movement
            return np.eye(4)

    tracker = FaceTracker()
    tracker.detector = Detector()
    for i in range(3):
        faces = await tracker.detect(np.zeros((240, 320, 3)), i, Robot())
        assert faces[0].pitch == 0


@pytest.mark.asyncio
async def test_tracker_publishes_facts_without_expression_mutation(monkeypatch):
    class Detector:
        SIZE = (320, 240)
        closed = False

        async def start(self):
            pass

        async def detect(self, _frame, _received_at):
            return [[80, 50, 80, 90, 0.9]]

        async def close(self):
            self.closed = True

    class Robot:
        media = None

        def get_frame(self):
            return np.zeros((240, 320, 3), np.uint8)

        def look_at_image(self, _x, _y, *, perform_movement):
            assert perform_movement is False
            return np.eye(4)

    class Sink:
        __slots__ = ("observation",)

    monkeypatch.setattr("loopy.motion.motion.FaceDetector", Detector)
    tracker, robot, sink = FaceTracker(), Robot(), Sink()
    robot.media = robot
    sink.observation = None
    task = asyncio.create_task(tracker.run(robot, sink))
    try:
        async with asyncio.timeout(1):
            while sink.observation is None:
                await asyncio.sleep(0.005)
        assert len(sink.observation.candidates) == 1
        assert tracker.frames == tracker.detections == 1
        # Gemini receives the same latest frame, without another camera pull.
        first = tracker.get_frame()
        assert first is tracker.get_frame() and first is not None
        with monkeypatch.context() as stale:
            stale.setattr("loopy.motion.motion.time.monotonic", lambda: tracker.last_frame + 1)
            assert tracker.get_frame() is None
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert tracker.detector.closed
    assert tracker.get_frame() is None


async def _until(predicate):
    async with asyncio.timeout(1):
        while not predicate():
            await asyncio.sleep(0.001)


@pytest.mark.asyncio
async def test_offered_frames_are_latest_only_and_stale_inference_is_discarded(monkeypatch):
    now = [10.0]
    gate = asyncio.Event()
    calls = []

    class Detector:
        SIZE = (320, 240)
        closed = False

        async def start(self):
            pass

        async def detect(self, frame, received_at):
            calls.append(received_at)
            await gate.wait()
            return [[80, 50, 80, 90, 0.9]]

        async def close(self):
            self.closed = True

    class Robot:
        def get_frame(self):
            raise AssertionError("Attention consumer must not read the camera")

        def look_at_image(self, x, y, *, perform_movement):
            assert not perform_movement
            return np.eye(4)

    monkeypatch.setattr("loopy.motion.motion.FaceDetector", Detector)
    monkeypatch.setattr("loopy.motion.motion.time", SimpleNamespace(monotonic=lambda: now[0]))
    tracker, motion, robot = FaceTracker(), Motion(), Robot()
    robot.media = robot
    frame = np.zeros((240, 320, 3), np.uint8)
    task = asyncio.create_task(tracker.run_offered(robot, motion))
    try:
        tracker.offer_frame(frame, received_at=10, sequence=1)
        await _until(lambda: len(calls) == 1)
        now[0] = 11
        tracker.offer_frame(frame, received_at=10.8, sequence=2)
        tracker.offer_frame(frame, received_at=11, sequence=3)
        gate.set()
        await _until(lambda: motion.observation is not None)
        assert calls == [10, 11]  # Frame 2 was replaced; stale frame 1 was not published.
        assert motion.observation.sequence == 3
        assert tracker.detections == 1 and tracker.available
        now[0] = 11.46
        assert not tracker.available
        assert tracker.get_frame() is None
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert tracker.detector.closed
    assert motion.observation is None and not tracker.available


@pytest.mark.asyncio
async def test_detector_failure_withdraws_tracking_without_ending_service(monkeypatch):
    class BrokenDetector:
        closed = False

        async def start(self):
            raise RuntimeError("Synthetic worker failure")

        async def close(self):
            self.closed = True

    monkeypatch.setattr("loopy.motion.motion.FaceDetector", BrokenDetector)
    tracker, motion = FaceTracker(), Motion()
    task = asyncio.create_task(tracker.run_offered(object(), motion))
    try:
        await _until(lambda: tracker.fault is not None)
        assert tracker.detector.closed and not tracker.available
        assert not task.done()  # A handled worker failure does not stop the host.
        assert not motion.tracking and motion.observation is None
        motion.revoke_outputs()
        assert not motion.tracking  # A later turn does not revive the failed worker.
        tracker.offer_frame(np.zeros((4, 4, 3)), received_at=10, sequence=1)
        assert tracker.get_frame() is None
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancelled_inference_joins_the_owned_worker(tmp_path):
    stub = tmp_path / "worker.py"
    stub.write_text(
        'import sys, time\nprint(\'{"ready":"0.10.18"}\', flush=True)\nsys.stdin.buffer.read(230408)\ntime.sleep(60)\n'
    )
    detector = FaceDetector(sys.executable)
    detector.worker = stub
    await detector.start()
    process = detector.process
    inference = asyncio.create_task(detector.detect(np.zeros((240, 320, 3), np.uint8)))
    await asyncio.sleep(0.02)
    inference.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(inference, 3)
    assert process.returncode is not None
    assert detector.process is None


@pytest.mark.asyncio
@pytest.mark.skipif(
    not Path(".venv-face/bin/python").exists(),
    reason="prepare the separate face environment",
)
async def test_native_worker_with_sdk_numpy_environment():
    detector = FaceDetector()
    try:
        await detector.start()
        process = detector.process
        blank = np.zeros((240, 320, 3), np.uint8)
        assert await detector.detect(blank, 10) == []
        assert await detector.detect(blank, 10.1) == []
    finally:
        await detector.close()
    assert process.returncode is not None


@pytest.mark.parametrize("first,second", [("look_left", "nod"), ("nod", "look_left")])
def test_new_head_action_replaces_old_path_without_restarting_it(first, second):
    motion = Motion()
    motion.expression.ease.value = 1
    feed_attention(motion, 10, 3, [candidate(yaw=-10, pitch=3)])
    motion.submit(first, 12)
    feed_attention(motion, 13, .4, [candidate(yaw=-10, pitch=3)])
    motion.submit(second, 12)
    motion.step(13.4, .02)
    expr = motion.expression
    assert motion._braking and motion._pending_head.action == second
    assert expr._look is None and expr.beats.beat is None
    now = 13.4
    for _ in range(80):
        now += .02
        motion.observation = Observation(round(now * 1000), now, (candidate(yaw=-10, pitch=3),))
        motion.step(now, .02)
        if not motion._braking:
            break
    assert not motion._braking
    if second == "nod":
        assert expr._look is None and expr.beats.beat.gesture.name == "nod"
    else:
        assert expr.beats.beat is None and expr._look is not None
    # The return from the wide look is paced by the shell envelope (the roll eases out before the
    # yaw may pass the edge at this pitch), so give tracking a little longer to settle.
    feed_attention(motion, now + .02, 8, [candidate(yaw=-10, pitch=3)])
    assert expr._look is None and expr.beats.beat is None
    assert motion.pose.yaw == pytest.approx(-10, abs=.5)


def test_pose_finishes_before_tracking_and_gaze_does_not_add_mood_motion():
    from loopy.motion.expression import HEAD_FIELDS

    motion = Motion(sway=True)
    motion.expression.ease.value = 1
    feed_attention(motion, 10, 3, [candidate(yaw=-10, pitch=3)])
    motion.express("perk")
    path = feed_attention(motion, 13, .5, [candidate(yaw=20, pitch=10)])
    # The requested pose reaches its authored head target before gaze resumes.
    assert min(p.pitch for p in path) == pytest.approx(-12)
    feed_attention(motion, 13.5, 4, [candidate(yaw=20, pitch=10)])
    origin = motion.pose
    motion.expression.mood.mirror("sad", 1)
    for pose in feed_attention(motion, 17.5, 3, [candidate(yaw=20, pitch=10)]):
        for field in (*HEAD_FIELDS, "body"):
            assert getattr(pose, field) == pytest.approx(getattr(origin, field), abs=.01)


def test_tracking_brakes_before_nod_clock_starts_and_preserves_full_gesture():
    motion = Motion()
    motion.expression.ease.value = 1
    feed_attention(motion, 10, 3, [candidate(yaw=0, pitch=0)])
    feed_attention(motion, 13, .4, [candidate(yaw=30, pitch=0)])
    assert motion.vel.yaw == pytest.approx(18)
    requested = motion.now
    motion.submit("nod", 12)
    previous = motion.vel.yaw
    for _ in range(80):
        now = motion.now + .02
        motion.observation = Observation(round(now * 1000), now, (candidate(yaw=30, pitch=0),))
        motion.step(now, .02)
        assert 0 <= motion.vel.yaw <= previous + 1e-9
        assert abs(motion.vel.yaw - previous) / .02 <= 60.001
        previous = motion.vel.yaw
        if motion.expression.beats.beat is not None:
            break
    beat = motion.expression.beats.beat
    assert beat is not None and beat.start > requested + .25
    assert motion.vel.yaw == pytest.approx(0)
    origin = motion.pose
    # Keep offering frames while the nod owns the whole head.
    path = feed_attention(motion, beat.start + .02, 1.3, [candidate(yaw=-20, pitch=15)])
    # The whole 12 deg, or all the shell envelope leaves below this turned pose.
    room = max(p for p in np.arange(origin.pitch, origin.pitch + 12.01, .05)
               if pose_clear(origin.roll, p, origin.yaw, origin.body, origin.x, origin.y, origin.z)) - origin.pitch
    assert room > 5
    assert max(p.pitch for p in path) - min(p.pitch for p in path) > min(11.8, room - .2)
    assert all(p.yaw == pytest.approx(origin.yaw) for p in path)
    assert path[-1].pitch == pytest.approx(origin.pitch)
    motion.step(beat.start + 1.32, .02)
    assert motion.expression.beats.beat is None


def test_optional_speech_sway_cannot_move_a_tracking_head():
    motion = Motion(sway=True)
    motion.expression.ease.value = 1
    feed_attention(motion, 10, 5, [candidate(yaw=0, pitch=0)])
    origin = motion.pose
    # Prevent a random expressive look so this measures the optional sway path.
    motion.expression._last_look_attempt = 15
    for _ in range(150):
        now = motion.now + .02
        motion.expression.hear_playback(np.full(480, .1, np.float32), now)
        motion.observation = Observation(round(now * 1000), now, (candidate(yaw=0, pitch=0),))
        pose = motion.step(now, .02)
        for field in ("roll", "pitch", "yaw", "body", "x", "y", "z"):
            assert getattr(pose, field) == pytest.approx(getattr(origin, field), abs=1e-5)


def test_comfort_zone_is_per_axis_including_exact_boundaries():
    attention = Attention()
    for i in range(6):
        observe(attention, i, i * .1, [candidate(yaw=0, pitch=0)])
    for i in range(6, 20):
        observe(attention, i, i * .1, [candidate(yaw=4, pitch=-4)])
        assert (attention.face.yaw, attention.face.pitch) == (0, 0)
    for i in range(20, 26):
        observe(attention, i, i * .1, [candidate(yaw=4.1, pitch=-4.1)])
    assert (attention.face.yaw, attention.face.pitch) == pytest.approx((2.1, -2.1))
    for i in range(26, 32):
        observe(attention, i, i * .1, [candidate(yaw=4.1, pitch=-4.1)])
        assert (attention.face.yaw, attention.face.pitch) == pytest.approx((2.1, -2.1))


@pytest.mark.parametrize("sign", [-1., 1.])
def test_physical_follow_closes_a_settled_camera_error_and_releases_to_the_model(sign):
    from types import SimpleNamespace

    from loopy.motion.body import Pose
    from loopy.perception.attention import FaceYawFeedback

    bearing = sign * 21.
    motion = Motion(initial=Pose(yaw=bearing, body=bearing))
    motion.face_yaw_feedback = FaceYawFeedback()
    motion.body_policy = SimpleNamespace(can_follow_face=lambda t: True, sample=lambda t, held: held,
                                         ears_in_motion=lambda t: False)
    person = candidate(.4, yaw=bearing)
    for tick in range(400):
        now = tick * .02
        if tick % 4 == 0:
            cmd = motion.pose.yaw
            # Reproduce the fixed command-to-measurement offset from the physical trial.
            motion.observation = Observation(tick, now, (person,), cmd, cmd - sign * 12.)
        motion.step(now, .02)
    assert abs(motion.pose.yaw - sign * 12. - bearing) <= 1.5
    assert sign * motion.face_yaw_feedback.trim > 10.
    motion.body_policy.can_follow_face = lambda t: False
    motion.step(8., .02)
    assert motion.face_yaw_feedback.trim == 0. and not motion.gaze_follower.active


def test_feedback_cannot_wind_up_at_a_clipped_goal_or_on_reused_exposures():
    from loopy.perception.attention import FaceYawFeedback

    feedback = FaceYawFeedback()
    person = candidate(.4, yaw=22.)
    for seq in range(50):
        now = .067 * seq
        obs = Observation(seq, now, (person,), 15., 9.)
        feedback.adjust(Face(22., 0., now), obs, now, allowed=True, candidate=person)
    assert feedback.trim == 0.
    obs = Observation(51, 3.5, (person,), 22., 9.)
    for i in range(18):
        feedback.adjust(Face(22., 0., 3.5), obs, 3.5+.02*i, allowed=True, candidate=person)
    assert feedback.trim == 0.
