"""ER-seeded local object tracking (--er-track). Synthetic frames, a real motion
writer, the real Supervisor/RuntimeOutputs boundary and a scripted ER socket.
No robot, camera or cloud."""
from __future__ import annotations

import asyncio
import datetime
import json
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.motion.body import BodyState
from loopy.motion.motion import Motion
from loopy.perception.attention import GazeFollower
from loopy.perception.fusion import (
    POSE_FIELDS,
    TRACK_SYSTEM,
    Calibration,
    ErRequest,
    FrameRef,
    GeometryPolicy,
    PoseHistory,
)
from loopy.perception.fusion import validate_track as validate
from loopy.perception.track import (
    FrameRing,
    LagEstimator,
    ObjectTracker,
    PatchTracker,
    TrackPoint,
    TrackPolicy,
    TrackSession,
    color_point,
)
from loopy.providers.er import Embodied, ErConfig, Trace, setup_message
from loopy.runtime.runtime import Channel, Effect, Scope, Source, State
from tests.test_er import Server, engaged, publish_frame, responses, say
from tests.test_loopy_host import rig, until
from tests.test_motion_handoffs import DT, er_look, follow, tracking_face
from tests.test_outputs import proposal
from tests.test_outputs import rig as output_rig

# ----- synthetic camera --------------------------------------------------------

RNG = np.random.default_rng(7)
BACKGROUND = (RNG.random((720, 1280)) * 255).astype(np.uint8)
OBJECT = (RNG.random((160, 160)) * 255).astype(np.uint8)


def test_named_color_checks_only_the_local_proposal_in_the_tagged_frame():
    import cv2

    image = np.full((720, 1280, 3), 160, np.uint8)
    cv2.circle(image, (480, 360), 55, (10, 14, 215), -1)
    jpeg = cv2.imencode('.jpg', image)[1].tobytes()
    assert color_point(jpeg, 'red cup with green writing', 375, 500) == (375, 500)
    assert color_point(jpeg, 'red cup', 485, 500) == pytest.approx((375, 500), abs=5)
    assert color_point(jpeg, 'red cup', 900, 500) is None
    assert color_point(jpeg, 'blue cup', 375, 500) is None
    assert color_point(jpeg, 'cup on a blue table', 375, 500) == (375, 500)
    dim = cv2.imencode('.jpg', (image * .2).astype(np.uint8))[1].tobytes()  # by lamplight it is as dark as a black cup by day, and still red
    assert color_point(dim, 'red cup', 375, 500) is None and color_point(dim, 'red cup', 375, 500, dim=True) == (375, 500)
    assert color_point(dim, 'blue cup', 375, 500, dim=True) is None


def scene(ox, oy, *, shift=0, visible=True):
    """1280x720 BGR: static textured room shifted by ``shift`` px (head motion), plus
    a distinct textured object whose centre is at (ox, oy) in full-res pixels."""
    room = np.roll(BACKGROUND, shift, axis=1).copy()
    if visible:
        x0, y0 = int(ox) - 80, int(oy) - 80
        room[y0:y0 + 160, x0:x0 + 160] = OBJECT
    return np.repeat(room[:, :, None], 3, axis=2)


def gray(frame):
    from loopy.perception.track import small_gray
    return small_gray(frame)


# ----- tracker, pure -----------------------------------------------------------


def test_patch_tracker_follows_an_object_through_head_motion_then_reports_its_loss():
    tracker = PatchTracker()
    assert tracker.start(gray(scene(600, 360)), 300, 180)
    for i in range(1, 61):
        ox, shift = 600 + 6 * i, 4 * i  # the object moves; the room slides under a turning head
        ok, score = tracker.update(gray(scene(ox + shift, 360, shift=shift)))
        assert ok and score > .8
        assert np.hypot(tracker.center[0] - (ox + shift) / 2, tracker.center[1] - 180) < 3
    trusted = [tracker.update(gray(scene(0, 0, shift=240, visible=False)))[0] for _ in range(5)]
    assert not any(trusted[1:])  # gone: the room alone never matches the seed


def test_seed_from_an_old_frame_catches_up_to_now_and_is_lost_when_it_leaves():
    ring = FrameRing(seconds=8)
    t = 100.0
    for i in range(45):  # 3 s at 15 fps; the object moved 270 px since ER's frame
        ring.push(t + i / 15, i + 1, gray(scene(500 + 6 * i, 400)))
    session = TrackSession(ring, seed_at=t, y=400 / 720 * 1000, x=500 / 1280 * 1000)
    assert session.seed() and session.status == "tracking" and session.catchup_frames == 44
    assert session.last.ok is True
    json.dumps({'ok': session.last.ok, 'score': session.last.score}, allow_nan=False)
    assert session.last.x == pytest.approx((500 + 6 * 44) / 1280 * 1000, abs=4)
    assert session.last.y == pytest.approx(400 / 720 * 1000, abs=6)
    lost = None
    for i in range(45, 80):
        point = session.step(t + i / 15, i + 1, gray(scene(0, 0, visible=False)))
        if session.status == "lost":
            lost = i
            break
        assert point is not None
    assert lost is not None and (lost - 45) / 15 <= TrackPolicy().lost_s + .15


def test_seed_needs_the_exact_frame_and_the_ring_is_bounded():
    ring = FrameRing(seconds=2, max_frames=10)
    for i in range(40):
        ring.push(i / 15, i + 1, np.zeros((360, 640), np.uint8))
    assert len(ring) == 10 and ring.nearest(0.0) is None and ring.nearest(39 / 15) == 9
    ring.push(1.0, 5, np.zeros((360, 640), np.uint8))  # an older sequence never enters
    assert len(ring) == 10
    session = TrackSession(ring, seed_at=0.0, y=500, x=500)
    assert not session.seed() and session.reason == "seed_frame_missing"


def test_lag_estimator_recovers_the_camera_lag_from_global_image_shift():
    times = np.arange(0, 12, .01)
    yaw = 20 * np.sin(2 * np.pi * .4 * times)
    pitch = 5 * np.sin(2 * np.pi * .3 * times + 1)
    estimator = LagEstimator(default=.5)
    rng = np.random.default_rng(1)
    for t0 in np.arange(1.5, 12, 1 / 15):
        t1 = t0 + 1 / 15
        dyaw = np.interp(t1 - .34, times, yaw) - np.interp(t0 - .34, times, yaw)
        dpitch = np.interp(t1 - .34, times, pitch) - np.interp(t0 - .34, times, pitch)
        estimator.add(t0, t1, 1.6 * dyaw + rng.normal(0, .3), -1.9 * dpitch + rng.normal(0, .3))
    assert estimator.fit(times, yaw, pitch) == pytest.approx(.34, abs=.03) and estimator.fit_r2 > .5
    still = LagEstimator(default=.5)
    for t0 in np.arange(1.5, 12, 1 / 15):
        still.add(t0, t0 + 1 / 15, rng.normal(0, .3), rng.normal(0, .3))
    assert still.fit(times, np.zeros_like(times), np.zeros_like(times)) == .5  # no motion: keep the default


def test_pose_history_interpolates_and_refuses_gaps():
    poses = PoseHistory()
    for i in range(10):
        poses.sample(10 + i * .02, 0, i * .1, i * 1.0)
    assert poses.at(10.03) == pytest.approx((0, .15, 1.5))
    assert poses.at(9.9) is None and poses.at(11) is None
    poses.sample(11.0, 0, 0, 0)  # a 0.8 s gap would hide motion
    assert poses.at(10.5) is None
    times, _roll, _pitch, yaw = poses.arrays()
    assert len(times) == 11 and yaw[3] == 3.0


def test_track_seed_skips_the_quiet_head_gate_but_keeps_argument_and_frame_checks():
    ref = FrameRef(7, "f7", 10.0, 640, 360, (0.0,) * 9, "commanded_target", 10.01)
    request = ErRequest("r1", "utterance", "transcript", Scope(1, 0), 1, 9.0, 20.0, "u", 1, True, None, (ref,), ())
    args = {"frame": 7, "y": 500, "x": 700, "label": "seal"}
    calibration, policy = Calibration.pinhole(), GeometryPolicy()
    outcome = validate(request, args, now=11, calibration=calibration, policy=policy)
    assert outcome.status == "commanded" and outcome.yaw < 0  # no pose coverage needed
    assert validate(request, {**args, "frame": 8}, now=11, calibration=calibration,
                    policy=policy).reason == "unknown_frame"
    assert validate(request, {**args, "x": 1001}, now=11, calibration=calibration,
                    policy=policy).reason == "invalid_arguments"
    assert validate(request, args, now=25, calibration=calibration, policy=policy).reason == "expired_frame"
    assert validate(request, args, now=11, calibration=None, policy=policy).reason == "no_calibration"


async def test_object_tracker_thread_seeds_catches_up_follows_and_reports_loss():
    tracker = ObjectTracker(policy=TrackPolicy(lost_s=.5))
    tracker.start()
    try:
        async def offer(i, frame):
            before = tracker.frames
            tracker.offer_frame(frame, received_at=100 + i / 15, sequence=i + 1)
            await until(lambda: tracker.frames > before)

        tracker.offer_frame(scene(400, 300), received_at=99.0, sequence=1)
        assert tracker.frames == 0  # disabled: nothing is buffered while not engaged
        tracker.enabled = True
        for i in range(30):
            await offer(i, scene(400 + 5 * i, 300))
        ident = tracker.seed(seed_at=100.0, y=300 / 720 * 1000, x=400 / 1280 * 1000)
        await until(lambda: any(e[0] == "seeded" for e in tracker._events))
        (kind, got, values), = tracker.poll()
        assert (kind, got) == ("seeded", ident) and values["catchup_frames"] == 29
        assert values["point"].x == pytest.approx((400 + 5 * 29) / 1280 * 1000, abs=4)
        tracker.promote(ident)
        for i in range(30, 40):
            await offer(i, scene(400 + 5 * i, 300))
        points = [v["point"] for k, g, v in tracker.poll() if k == "point" and g == ident]
        assert len(points) >= 8 and all(p.ok for p in points)  # promotion lands within a frame
        assert points[-1].x == pytest.approx((400 + 5 * 39) / 1280 * 1000, abs=4)
        for i in range(40, 60):
            await offer(i, scene(0, 0, visible=False))
        events = tracker.poll()
        assert ("ended", ident) in [(k, g) for k, g, _v in events]
        assert not tracker.active and tracker.status()["step_ms_p95"] < 50
        tracker.reset()
        await until(lambda: len(tracker.ring) == 0)
    finally:
        tracker.close()


async def test_a_tracker_bug_faults_the_tracker_only():
    tracker = ObjectTracker()
    tracker.enabled = True
    tracker.start()
    try:
        tracker.offer_frame(np.zeros((720, 1280, 3), np.uint8), received_at=1.0, sequence=1)
        await until(lambda: tracker.frames == 1)
        ident = tracker.seed(seed_at=1.0, y=500, x=500)
        await until(lambda: tracker.poll())
        tracker.promote(ident)
        tracker.offer_frame("not an image", received_at=2.0, sequence=2)
        await until(lambda: tracker.fault is not None)
        assert tracker.fault.startswith("tracker_failed:")
        tracker.offer_frame(np.zeros((720, 1280, 3), np.uint8), received_at=3.0, sequence=3)
        assert tracker._offered is None  # a faulted tracker refuses frames
    finally:
        tracker.close()


# ----- the single motor writer -------------------------------------------------


def admit_track(motion, permitted, yaw=-20.0, pitch=-5.0, ident="er-track"):
    effect = er_look(ident)
    permitted.add(effect.id)
    assert motion.track_at(yaw, pitch, effect=effect, ttl=8) == "Queued track_at."
    for _ in range(100):  # a moving head brakes first; the lease starts on application
        follow(motion, 1, 10)
        if motion.tracking_object:
            return effect
    raise AssertionError("track was never applied")


def track_face(face_yaw=10.0):
    motion, permitted = tracking_face(face_yaw)
    motion.object_follower = GazeFollower(max_speed=24)
    return motion, permitted


def test_an_object_track_follows_at_the_face_tracking_cap_and_face_tracking_waits():
    motion, permitted = track_face(10)
    effect = admit_track(motion, permitted)
    poses = []
    for i in range(200):  # the object drifts right at 3 deg/s while the face stays at +10
        assert motion.update_track(effect, -20 + .06 * i, -5, motion.now)
        poses += follow(motion, 1, 10)
    assert motion.tracking_object and motion.object_follower.active and not motion.gaze_follower.active
    yaws = np.array([p.yaw for p in poses])
    speed = np.diff(yaws) / DT
    assert max(abs(speed)) <= 24.01 and max(abs(np.diff(speed) / DT)) <= 60.01
    assert yaws[-1] == pytest.approx(-20 + .06 * 199, abs=1.5)
    assert poses[-1].pitch == pytest.approx(-5, abs=1)
    assert motion.expression.object_tracking  # no automatic glance may leave the object


def test_only_the_lease_owner_moves_the_target_and_only_embodied_may_track():
    motion, permitted = track_face(10)
    permitted.add("too-long")
    with pytest.raises(ValueError):
        motion.track_at(0, 0, effect=er_look("too-long"), ttl=60)
    effect = admit_track(motion, permitted)
    stranger = er_look("someone-else")
    permitted.add(stranger.id)
    assert not motion.update_track(stranger, 30, 0, motion.now)
    assert not motion.update_track(effect, float("nan"), 0, motion.now)
    primary = Effect("live", Scope(1, 0), Source.PRIMARY, Channel.MOTION, "look_at", 1e9)
    permitted.add(primary.id)
    assert motion.track_at(0, 0, effect=primary, ttl=5) == "Expired or not owner; nothing queued."
    assert motion.track_at(0, 0, effect=stranger, ttl=5) == "Body unavailable; no movement queued."


def test_a_finished_track_holds_a_quiet_frame_then_face_tracking_resumes_smoothly():
    motion, permitted = track_face(10)
    effect = admit_track(motion, permitted)
    for _ in range(150):
        motion.update_track(effect, -20, -5, motion.now)
        follow(motion, 1, 10)
    assert motion.pose.yaw == pytest.approx(-20, abs=1)
    assert motion.end_track(effect)
    held = follow(motion, round(Motion.EMBODIED_SETTLE_S / DT) - 1, 10)
    assert all(abs(p.yaw - held[0].yaw) < .5 for p in held)  # decelerates and holds, no swing
    poses = follow(motion, 300, 10)
    assert not motion.tracking_object and motion.gaze_follower.active
    assert "gaze" not in motion._effects  # nothing left claimed
    yaws = np.array([held[-1].yaw] + [p.yaw for p in poses])
    assert max(abs(np.diff(yaws) / DT)) <= 24.01
    assert yaws[-1] == pytest.approx(10, abs=2.5)


def test_revocation_ends_a_track_at_once_and_updates_are_then_ignored():
    motion, permitted = track_face(10)
    effect = admit_track(motion, permitted)
    permitted.clear()  # PRIMARY preemption, ER cancel, interrupt, sleep or fault
    motion.revoke_invalid_effects()
    assert not motion.tracking_object and not motion.update_track(effect, -30, 0, motion.now)
    poses = follow(motion, 300, 10)
    assert motion.gaze_follower.active and poses[-1].yaw == pytest.approx(10, abs=2.5)


def test_revoke_outputs_clears_a_track_like_sleep_fault_and_interrupt_do():
    motion, permitted = track_face(10)
    admit_track(motion, permitted)
    motion.revoke_outputs()
    assert motion._track_target is None and not motion._tracking_object and motion._embodied_gaze is None


def test_a_track_handing_over_to_a_new_track_does_not_brake_to_a_stop():
    motion, permitted = track_face(10)
    first = admit_track(motion, permitted)
    for i in range(60):
        motion.update_track(first, -20 + .5 * i, -5, motion.now)  # a moving object: a moving head
        follow(motion, 1, 10)
    moving = abs(motion.vel.yaw)
    assert moving > 5
    permitted.discard(first.id)
    motion.revoke_invalid_effects()
    second = er_look("er-track-2")
    permitted.add(second.id)
    assert motion.track_at(motion.pose.yaw + 10, -5, effect=second, ttl=8) == "Queued track_at."
    poses = follow(motion, 5, 10)
    assert motion.tracking_object and motion._embodied_gaze[0] == second
    assert min(abs(np.diff([p.yaw for p in poses])) / DT) > moving / 2


# ----- output boundary with the real supervisor ------------------------------


async def embodied_track(runtime, outputs, motion):
    er = proposal(runtime, "er-track", Channel.MOTION, "look_at", source=Source.EMBODIED)
    assert outputs.track_at(er, -20, -5, ttl=8) == "Queued track_at."
    for _ in range(60):
        motion.step(motion.now + .02, .02)
        assert outputs.update_track(er, -20, -5, motion.now) or not outputs.tracking_object(er)
    assert outputs.tracking_object(er) and motion.pose.yaw < -10
    return er


async def test_primary_motion_preempts_an_object_track():
    async with output_rig() as (runtime, outputs, _audio, motion, _media):
        er = await embodied_track(runtime, outputs, motion)
        live = proposal(runtime, "live-look", Channel.MOTION, "look_right", source=Source.PRIMARY)
        assert outputs.motion(live) == "Queued look_right."
        assert not runtime.permits(er) and not outputs.tracking_object(er)
        assert not outputs.update_track(er, 20, 0, motion.now)
        yaws = [motion.step(motion.now + .02, .02).yaw for _ in range(40)]
        assert yaws[-1] == pytest.approx(-15, abs=.5)  # Live's own look, not ER's object


@pytest.mark.parametrize("words,focus", [("Stop looking for it.", "attention"),
                                         ("Please stop following the ball.", "attention"),
                                         ("Look back at me.", "speaker")])
async def test_spoken_stop_releases_the_tracking_writer_and_rejects_late_points(words, focus):
    from loopy.contracts.embodiment import valid_body_args
    from loopy.motion.body_policy import BodyPolicy
    from loopy.providers.gpt_intent import local_request

    async with output_rig() as (runtime, outputs, _audio, motion, _media):
        er = await embodied_track(runtime, outputs, motion)
        host = SimpleNamespace(clock=runtime._clock, outputs=outputs, runtime=runtime, motion=motion)
        motion.body_policy = BodyPolicy(host, SimpleNamespace(uses_conversation=True), lambda: motion.pose)
        name, args = local_request(words)
        assert valid_body_args(name, args) and args['focus'] == focus
        primary = proposal(runtime, 'release', Channel.MOTION, name, source=Source.PRIMARY)
        assert outputs.body_tool(primary, args)['status'] == 'released'
        assert not runtime.permits(er) and not outputs.update_track(er, 20, 0, motion.now)
        assert outputs.last_primary_motion_at > -math.inf


@pytest.mark.parametrize("event", ["cancel", "interrupt", "sleep", "fault"])
async def test_cancel_interrupt_sleep_and_fault_end_an_object_track(event):
    async with output_rig() as (runtime, outputs, _audio, motion, _media):
        er = await embodied_track(runtime, outputs, motion)
        if event == "cancel":
            assert runtime.revoke_effect(er.id).accepted
        elif event == "interrupt":
            runtime.interrupt()
        elif event == "sleep":
            runtime.sleep()
            await until(lambda: motion.body.state == BodyState.WINDING_DOWN)
        else:
            runtime.fail(runtime.snapshot.scope, "test_fault")
            assert motion.body.state == BodyState.HELD
        assert not runtime.permits(er) and not motion.tracking_object
        assert not outputs.update_track(er, 20, 0, motion.now)
        motion.step(motion.now + .02, .02)
        assert motion._track_target is None and not motion.expression.object_tracking


async def test_a_track_is_refused_while_primary_motion_is_queued():
    async with output_rig() as (runtime, outputs, _audio, motion, _media):
        live = proposal(runtime, "live-nod", Channel.MOTION, "nod", source=Source.PRIMARY)
        assert outputs.motion(live) == "Queued nod."
        er = proposal(runtime, "er-track", Channel.MOTION, "look_at", source=Source.EMBODIED)
        assert outputs.track_at(er, -20, -5, ttl=8) == "Busy. Nothing queued."


# ----- Embodied: ER seeds, the tracker follows, ER re-grounds ------------------


class FakeTracker:
    """The ObjectTracker interface, scripted by the test."""

    def __init__(self):
        self.enabled = False
        self.events: list = []
        self.seeds: list = []
        self.promoted: list = []
        self.cancelled: list = []
        self.resets = 0
        self.lag = SimpleNamespace(value=0.0, fit=lambda *_a, **_k: 0.0)
        self.policy = TrackPolicy()

    def seed(self, *, seed_at, y, x):
        self.seeds.append((len(self.seeds) + 1, seed_at, y, x))
        return len(self.seeds)

    def promote(self, ident):
        self.promoted.append(ident)

    def cancel(self, ident=None):
        self.cancelled.append(ident)

    def reset(self):
        self.resets += 1

    def poll(self):
        events, self.events = self.events, []
        return events

    def status(self):
        return {"fake": True}

    def emit(self, kind, ident, **values):
        self.events.append((kind, ident, values))


def factory(server, now, tracker, trace=None, decided=(True,), **changes):
    async def instant(_seconds):
        await asyncio.sleep(0)

    config = ErConfig(**{"mode": "on", "heartbeat_s": 0, "paid_tier": True, "track": True, **changes})

    def build(host):
        return Embodied(host.runtime, host.outputs, host.hub, host.motion, server.open, config=config,
                        calibration=Calibration.pinhole(), clock=lambda: now[0], trace=trace,
                        audible=lambda: host.outputs.speech_audible, live_decided=lambda _u: decided[0],
                        session_sleep=instant, today=lambda: datetime.date(2026, 9, 27), tracker=tracker)
    return build


def responder(*, track=("look_at_point", {"y": 500, "x": 650, "label": "seal pup"})):
    """First turn: a look at the tagged frame. A [TRACKING] turn: ``track`` on its frame."""
    def respond(message):
        parts = message["clientContent"]["turns"][0]["parts"]
        frames = [int(p["text"][7:-1]) for p in parts if p.get("text", "").startswith("[FRAME ")]
        tracking = any(p.get("text", "").startswith("[TRACKING]") for p in parts)
        name, args = track if tracking else ("look_at_point", {"y": 500, "x": 650, "label": "seal pup"})
        return [(name, {**args, "frame": frames[-1]} if name == "look_at_point" else args)]
    return respond


def cover_poses(host, now, advance=.3):
    """Advance the fake clock with gap-free commanded-pose samples up to it."""
    poses, pose = host.embodied.poses, host.motion.pose
    last = poses._samples[-1][0] if poses._samples else now[0] - 1
    now[0] = max(now[0], last) + advance
    t = last + .02
    while t < now[0]:
        poses.sample(t, pose.roll, pose.pitch, pose.yaw)
        t += .02
    poses.sample(now[0], pose.roll, pose.pitch, pose.yaw)


async def feed(host, now, tracker, seconds, *, y=500.0, x=650.0):
    """The tracker keeps reporting the thing, frame after frame, while time passes."""
    end = now[0] + seconds
    while now[0] < end and host.embodied._track is not None:
        cover_poses(host, now, .2)
        tracker.emit("point", host.embodied._track.tid, point=point(now, y, x))
        await asyncio.sleep(.02)


def fresh_frame(host, now):
    """A cloud frame captured now, without moving the clock (tracks stay fed)."""
    from loopy.contracts.observations import PoseObservation
    from tests.test_er import JPEG
    pose = tuple(getattr(host.motion.pose, f) for f in POSE_FIELDS)
    return host.hub.publish_video(JPEG, captured_at=now[0] - .05,
                                  pose=PoseObservation(pose, now[0] - .05, "commanded_target"))


def point(now, y=500.0, x=650.0, *, ok=True, score=.95):
    return TrackPoint(y, x, score, ok, now[0] - .05)


async def admitted(host, motion, now, tracker, server):
    """A spoken look request seeds the tracker, then admits one track lease."""
    await engaged(host, motion, now)
    video = publish_frame(host, now, quiet=False)  # a moving head: the one-shot look would refuse it
    now[0] += .2
    say(host, "Loopy, look at the seal pup")
    await until(lambda: tracker.seeds)
    assert tracker.seeds[0][1] == video.captured_at  # the exact frame ER saw, by camera receipt time
    await until(lambda: responses(server.wire))
    assert responses(server.wire)[0]["response"] == {"status": "deferred", "reason": "seeding"}
    cover_poses(host, now)
    tracker.emit("seeded", 1, point=point(now), catchup_frames=20, catchup_ms=22.0)
    await until(lambda: host.embodied._track is not None)
    assert tracker.promoted == [1]
    for _ in range(5):  # the writer applies the queued track on its next ticks
        motion.step(motion.now + .02, .02)
    return host.embodied._track


@pytest.mark.parametrize("outcome", ["fresh", "lost", "interrupted"])
async def test_play_retries_unclaimed_seed_only_with_a_fresh_point_and_same_utterance(outcome):
    now, server, tracker = [100.0], Server(responder()), FakeTracker()
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, find_again=True)) as (
            host, _audio, motion, _clock):
        await engaged(host, motion, now)
        publish_frame(host, now, quiet=False)
        now[0] += .2
        host.outputs.policy_admission = lambda *_args, **_kw: False
        say(host, "Loopy . Follow the seal pup.")
        await until(lambda: tracker.seeds)
        cover_poses(host, now)
        tracker.emit("seeded", 1, point=point(now))
        er = host.embodied
        await until(lambda: any(s.retry_at for s in er._seeds.values()))
        assert not tracker.promoted and not motion.tracking_object
        host.outputs.policy_admission = lambda *_args, **_kw: True
        cover_poses(host, now, .6)
        if outcome == "interrupted":
            host.runtime.interrupt()
        if outcome != "lost":
            tracker.emit("candidate", 1, point=point(now, x=450))
        await until(lambda: er._deferred is None)
        if outcome == "fresh":
            assert tracker.promoted == [1]
            motion.step(motion.now + .02, .02)
            assert motion._track_target.yaw > motion.pose.yaw  # the new point crossed the centre
        else:
            assert not tracker.promoted and not motion.tracking_object


async def test_a_look_seeds_the_tracker_and_the_head_follows_the_tracked_point(tmp_path):
    now, server, tracker = [100.0], Server(responder()), FakeTracker()
    trace = Trace(tmp_path / "er.jsonl", clock=lambda: now[0])
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, trace)) as (host, _a, motion, _c):
        track = await admitted(host, motion, now, tracker, server)
        assert tracker.enabled and track.effect.source == Source.EMBODIED
        lease, target = motion._embodied_gaze, motion._track_target
        assert lease[0] == track.effect and lease[1] == pytest.approx(motion.now + 30, abs=.2)
        assert target.yaw < -5 and abs(target.pitch) < 2  # right of centre, from the tracked point
        motion.object_follower = GazeFollower(max_speed=24)
        for _ in range(30):
            motion.step(motion.now + .02, .02)
        assert motion.tracking_object and host.outputs.tracking_object(track.effect)
        before = motion._track_target
        cover_poses(host, now)
        tracker.emit("point", 1, point=point(now, 480, 300))  # the seal moved to the left
        await until(lambda: motion._track_target != before)
        assert motion._track_target.yaw > 5 and track.points == 1
        for _ in range(100):
            motion.step(motion.now + .02, .02)
        assert motion.pose.yaw > 0
        status = host.status()["embodied"]
        assert status["counts"]["tracks"] == 1 and status["track"]["label"] == "seal pup"
        await asyncio.to_thread(trace.close)
    kinds = [json.loads(line)["kind"] for line in (tmp_path / "er.jsonl").read_text().splitlines()]
    assert "track_seed" in kinds and "track_start" in kinds and "track_point" in kinds


async def test_a_failed_seed_falls_back_to_the_one_shot_look_under_the_quiet_gate():
    now, server, tracker = [100.0], Server(responder()), FakeTracker()
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker)) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now, quiet=True)
        now[0] += .2
        say(host, "Loopy, look at the seal pup")
        await until(lambda: responses(server.wire))
        tracker.emit("failed", 1, reason="lost_in_catchup")
        await until(lambda: not motion.intents.empty())
        intent = motion.intents.get_nowait()
        assert intent.action == "look_at" and host.embodied._track is None
        assert host.embodied.counts["seed_failures"] == 1 and host.embodied.counts["commanded"] == 1


async def test_er_regrounds_the_live_track_in_place_and_an_ack_ends_it():
    now, server, tracker = [100.0], Server(), FakeTracker()
    turns = []

    def respond(message):
        parts = message["clientContent"]["turns"][0]["parts"]
        frames = [int(p["text"][7:-1]) for p in parts if p.get("text", "").startswith("[FRAME ")]
        tracking = [p["text"] for p in parts if p.get("text", "").startswith("[TRACKING]")]
        turns.append(tracking)
        if tracking and len(turns) >= 3:
            return [("ack", {})]
        return [("look_at_point", {"frame": frames[-1], "y": 520, "x": 640, "label": "seal pup"})]
    server.responder = respond
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, reground_s=1.0)) as (
            host, _a, motion, _c):
        track = await admitted(host, motion, now, tracker, server)
        for _ in range(30):
            motion.step(motion.now + .02, .02)
        await until(lambda: host.embodied.session.idle)
        await feed(host, now, tracker, 1.1)
        fresh_frame(host, now)
        await until(lambda: len(turns) == 2)
        assert turns[1] == ["[TRACKING] Loopy's head is following: seal pup. Call look_at_point on it in this "
                            "frame, look_at_point on something that matters more, or ack if it is gone."]
        await until(lambda: len(tracker.seeds) == 2)
        cover_poses(host, now, .05)
        tracker.emit("seeded", 2, point=point(now, 520, 640))
        await until(lambda: tracker.promoted == [1, 2])
        assert host.embodied._track is track and track.regrounds == 1 and track.tid == 2
        assert host.embodied.counts["tracks"] == 1  # the same lease: no brake, no new effect
        assert host.runtime.permits(track.effect)
        await until(lambda: host.embodied.session.idle)
        await feed(host, now, tracker, 1.1)
        fresh_frame(host, now)
        await until(lambda: host.embodied._track is None)  # ER no longer sees it
        assert host.embodied.counts["track_ends"] == 1 and motion._track_target is None


@pytest.mark.parametrize("release", [False, True])
async def test_a_spoken_look_during_a_track_still_waits_for_lives_decision(release):
    now, server, tracker, decided = [100.0], Server(responder()), FakeTracker(), [True]
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, decided=decided, reground_s=0,
                                                          find_again=release)) as (
            host, _a, motion, _c):
        track = await admitted(host, motion, now, tracker, server)
        decided[0] = False  # Live has not answered the new words yet
        host.outputs.last_primary_release_at = now[0] - 10  # unrelated earlier release
        fresh_frame(host, now)
        say(host, "Loopy, now the other one", live_id="e:0:u:2")
        await until(lambda: len(tracker.seeds) == 2)
        cover_poses(host, now, .05)
        tracker.emit("seeded", 2, point=point(now, 400, 300))
        await until(lambda: host.embodied._deferred is not None
                    and host.embodied._seeds[host.embodied._deferred[3]].state == "seeded")
        await asyncio.sleep(.05)
        assert tracker.promoted == [1] and track.regrounds == 0  # the old track keeps the gaze meanwhile
        if release:
            host.outputs.last_primary_release_at = now[0]  # already decided, still speaking
        else:
            decided[0] = True
        await until(lambda: tracker.promoted == [1, 2])
        assert host.embodied._track is track and track.regrounds == 1
        if release:
            assert host.embodied._object.seen == now[0] and host.embodied._search is None


async def test_a_successful_track_at_its_time_limit_is_not_an_application_failure():
    now, server, tracker = [100.], Server(responder()), FakeTracker()
    build = factory(server, now, tracker, track_s=2., track_cap_s=2., reground_s=0)
    async with rig(clock=lambda: now[0], embodied=build) as (host, _a, motion, _c):
        await admitted(host, motion, now, tracker, server)
        assert motion.tracking_object
        await feed(host, now, tracker, 2.5)
        await until(lambda: host.embodied._track is None)
        assert host.embodied.trace.events[-1]["reason"] == "lease_expired"
        assert tracker.cancelled == [1]


async def test_a_track_gives_up_without_ers_confirmation_and_when_the_tracker_loses_it():
    now, server, tracker = [100.0], Server(responder()), FakeTracker()
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, reground_s=0, track_s=2.0)) as (
            host, _a, motion, _c):
        await admitted(host, motion, now, tracker, server)
        await feed(host, now, tracker, 2.6)
        await until(lambda: host.embodied._track is None)
        assert tracker.cancelled[-1] == 1  # unconfirmed for track_s: stop following
        assert host.embodied.trace.events[-1]["reason"] == "unconfirmed"
        # A second request: the tracker reports the thing lost.
        fresh_frame(host, now)
        say(host, "Loopy, and the other one", live_id="e:0:u:2")
        await until(lambda: len(tracker.seeds) == 2)
        cover_poses(host, now, .05)
        tracker.emit("seeded", 2, point=point(now))
        await until(lambda: host.embodied._track is not None)
        assert host.embodied.counts["tracks"] == 2  # the first one's settling lease was not "busy"
        tracker.emit("ended", 2, reason="lost")
        await until(lambda: host.embodied._track is None)
        assert host.embodied.counts["track_ends"] == 2


async def test_a_tracked_point_out_of_reach_ends_the_track():
    now, server, tracker = [100.0], Server(responder()), FakeTracker()
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, reground_s=0)) as (
            host, _a, motion, _c):
        await admitted(host, motion, now, tracker, server)
        host.embodied.policy = GeometryPolicy(reach_yaw=10)
        for _ in range(4):
            cover_poses(host, now, .2)
            tracker.emit("point", 1, point=point(now, 500, 50))  # far right: beyond reach
            await asyncio.sleep(.03)
        await until(lambda: host.embodied._track is None)


async def test_shadow_tracks_and_traces_without_moving(tmp_path):
    now, server, tracker = [100.0], Server(responder()), FakeTracker()
    trace = Trace(tmp_path / "er.jsonl", clock=lambda: now[0])
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, trace, mode="shadow")) as (
            host, _a, motion, _c):
        track = await admitted(host, motion, now, tracker, server)
        assert track.effect is None and motion.intents.empty()
        tracker.emit("point", 1, point=point(now, 480, 400))  # moved left, still inside the head's reach
        await until(lambda: track.points == 1)
        assert motion._track_target is None and motion.intents.empty()
        await asyncio.to_thread(trace.close)
    events = [json.loads(line) for line in (tmp_path / "er.jsonl").read_text().splitlines()]
    assert any(e["kind"] == "track_start" and e["shadow"] for e in events)
    assert any(e["kind"] == "track_point" and e["shadow"] for e in events)


async def test_sleep_stops_tracking_and_disables_the_tracker():
    from tests.test_loopy_host import sleep

    now, server, tracker = [100.0], Server(responder()), FakeTracker()
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker)) as (host, _a, motion, _c):
        track = await admitted(host, motion, now, tracker, server)
        resets = tracker.resets
        await sleep(host)
        await until(lambda: host.embodied._track is None)
        assert not tracker.enabled and tracker.resets > resets
        assert not host.runtime.permits(track.effect)


# ----- re-grounding while people talk (stage A, 2026-09-27) ---------------------


def talk_responder(kinds, *, spoken=("ack", {}), tracking=None):
    """The first turn looks at the seal pup. Later [TRACKING] turns answer
    ``tracking`` (default: the same thing again); spoken turns answer ``spoken``."""
    def respond(message):
        parts = message["clientContent"]["turns"][0]["parts"]
        frames = [int(p["text"][7:-1]) for p in parts if p.get("text", "").startswith("[FRAME ")]
        asked = any(p.get("text", "").startswith("[TRACKING]") for p in parts)
        kinds.append("tracking" if asked else "spoken")
        look = ("look_at_point", {"y": 500, "x": 650, "label": "seal pup"})
        calls = [look] if len(kinds) == 1 else (tracking or [look]) if asked else [spoken]
        return [(name, {**args, "frame": frames[-1]} if name == "look_at_point" else args) for name, args in calls]
    return respond


def asked(server):
    """[TRACKING] turns sent so far, answered or not."""
    return sum("[TRACKING]" in json.dumps(t) for t in server.wire.turns())


async def answer_seeds(host, now, tracker, done):
    """Each new tracker seed catches up at once, on the point ER chose."""
    await asyncio.sleep(.02)
    for tid, _at, y, x in tracker.seeds[len(done):]:
        cover_poses(host, now, .05)
        tracker.emit("seeded", tid, point=point(now, y, x))
        done.append(tid)
    await asyncio.sleep(.02)


async def test_continuous_talk_does_not_starve_a_live_tracks_regrounds():
    """Stage A: a spoken request was always queued when ER freed up, so timed
    re-grounds never went and 3 of 4 tracks ended unconfirmed at 0-1 re-grounds."""
    now, kinds, tracker = [100.0], [], FakeTracker()
    server = Server(talk_responder(kinds))
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, reground_s=2.0, track_s=5.0)) as (
            host, _a, motion, _c):
        track = await admitted(host, motion, now, tracker, server)
        seeded = [1]
        await until(lambda: host.embodied.session.idle)
        server.hold = True  # ER answers only when the test releases a turn
        for n in range(2, 13):  # about 12 s of talk: a new transcript every turn
            fresh_frame(host, now)
            say(host, f"and here is another thing, number {n}", live_id=f"e:0:u:{n}")
            await feed(host, now, tracker, 1.0)
            server.release()
            await answer_seeds(host, now, tracker, seeded)
            if host.embodied._track is None:
                break
        assert host.embodied._track is track, list(host.embodied.trace.events)[-3:]
        assert kinds.count("tracking") >= 3 and track.regrounds >= 3
        assert kinds.count("spoken") >= 5  # the spoken requests still went, in turn
        assert host.embodied.counts["tracks"] == 1 and host.runtime.permits(track.effect)


async def test_a_regrounding_already_in_flight_keeps_its_track_until_er_answers():
    """Stage A track 4: the re-ground went out 0.2 s before the window closed and
    the track ended while ER was answering it."""
    now, kinds, tracker = [100.0], [], FakeTracker()
    server = Server(talk_responder(kinds))
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, reground_s=3.0, track_s=4.0)) as (
            host, _a, motion, _c):
        track = await admitted(host, motion, now, tracker, server)
        await until(lambda: host.embodied.session.idle)
        grounded = track.grounded
        server.hold = True
        fresh_frame(host, now)
        say(host, "tell me about your day", live_id="e:0:u:2")  # holds the socket past the due time
        await until(lambda: server.held)
        await feed(host, now, tracker, grounded + 3.1 - now[0])
        fresh_frame(host, now)
        server.release()  # the spoken turn ends with an ack; the re-ground is overdue
        await feed(host, now, tracker, .6)
        assert asked(server) == 1 and now[0] - grounded < 4.0
        await feed(host, now, tracker, grounded + 4.8 - now[0])  # the window closes while ER answers
        assert host.embodied._track is track
        server.release()
        await answer_seeds(host, now, tracker, [1])
        await until(lambda: track.regrounds == 1)
        assert host.embodied._track is track and track.grounded > grounded + 4


@pytest.mark.parametrize("y, x, kept", [(510, 660, True), (500, 900, False)])
async def test_a_spoken_look_at_the_tracked_thing_confirms_the_track_without_moving_it(y, x, kept):
    """Stage A track 1: r3 pointed at the tracked face but, as a spoken look, waited
    for Live and was superseded; the track then ended unconfirmed."""
    now, kinds, tracker, decided = [100.0], [], FakeTracker(), [True]
    server = Server(talk_responder(kinds, spoken=("look_at_point", {"y": y, "x": x, "label": "seal pup"})))
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, decided=decided, reground_s=0,
                                                          track_s=3.0)) as (host, _a, motion, _c):
        track = await admitted(host, motion, now, tracker, server)
        admitted_at = track.grounded
        decided[0] = False  # Live never decides on the new words
        await feed(host, now, tracker, 2.0)  # the tracker holds the thing at (500, 650)
        frame = fresh_frame(host, now)
        say(host, "isn't it cute", live_id="e:0:u:2")
        await until(lambda: len(tracker.seeds) == 2)
        assert track.confirmed == int(kept)
        await feed(host, now, tracker, 2.0)  # past the original window
        if kept:
            assert now[0] - admitted_at > 3.5
            assert host.embodied._track is track and track.grounded == pytest.approx(frame.captured_at)
            assert tracker.promoted == [1] and track.regrounds == 0  # only the window moved
            assert any(e["kind"] == "track_confirmed" for e in host.embodied.trace.events)
        else:
            await until(lambda: host.embodied._track is None)
            assert host.embodied.trace.events[-1]["reason"] == "unconfirmed"


async def test_a_trailing_ack_after_ers_tracking_look_does_not_end_the_track():
    """Stage A r14: ER looked at the seal, then added an ack; the ack ended the track."""
    now, kinds, tracker = [100.0], [], FakeTracker()
    server = Server(talk_responder(kinds, tracking=[
        ("look_at_point", {"y": 500, "x": 650, "label": "seal pup"}), ("ack", {})]))
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, reground_s=1.0)) as (
            host, _a, motion, _c):
        track = await admitted(host, motion, now, tracker, server)
        await until(lambda: host.embodied.session.idle)
        await feed(host, now, tracker, 1.1)
        fresh_frame(host, now)
        await until(lambda: len(tracker.seeds) == 2)
        await until(lambda: host.embodied.session.idle)  # the look and the ack both answered
        assert host.embodied._track is track  # still seeding the look: the ack is not "gone"
        await answer_seeds(host, now, tracker, [1])
        await until(lambda: track.regrounds == 1)
        assert host.embodied._track is track


async def test_a_regrounding_look_that_cannot_be_followed_to_now_ends_the_track():
    """Stage A r14: ER pointed at the seal as it left the view; the seed was lost in
    catch-up and the old track had drifted onto the shirt."""
    now, kinds, tracker = [100.0], [], FakeTracker()
    server = Server(talk_responder(kinds, tracking=[
        ("look_at_point", {"y": 500, "x": 650, "label": "seal pup"}), ("ack", {})]))
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, reground_s=1.0)) as (
            host, _a, motion, _c):
        track = await admitted(host, motion, now, tracker, server)
        await until(lambda: host.embodied.session.idle)
        await feed(host, now, tracker, 1.1)
        fresh_frame(host, now)
        await until(lambda: len(tracker.seeds) == 2)
        tracker.emit("failed", 2, reason="lost_in_catchup")
        await until(lambda: host.embodied._track is None)
        end = next(e for e in reversed(host.embodied.trace.events) if e["kind"] == "track_end")
        assert end["reason"] == "reground_lost" and track.regrounds == 0
        assert not host.runtime.permits(track.effect) or motion._track_target is None


async def test_speech_onset_yields_the_idle_socket_to_a_due_reground():
    """Audio arm: an onset takes any idle socket, so a re-ground that fell due
    between turns never went (stage A tracks 2 and 4)."""
    now, kinds, tracker = [100.0], [], FakeTracker()
    server = Server(talk_responder(kinds))
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, arm="audio", reground_s=2.0,
                                                          track_s=8.0)) as (host, _a, motion, _c):
        track = await admitted(host, motion, now, tracker, server)
        await until(lambda: host.embodied.session.idle)
        await feed(host, now, tracker, 2.1)  # the re-ground is due
        fresh_frame(host, now)
        server.hold = True
        loud = (np.sin(np.arange(320) / 3) * 8000).astype("<i2").tobytes()
        for _ in range(10):  # the person starts talking in the same instant
            host.ingest_audio(loud)
        assert host.embodied.counts["audio_fallbacks"] == 1
        await feed(host, now, tracker, .4)
        assert asked(server) == 1  # the re-ground took the socket, not an audio turn
        assert not [m for m in server.wire.sent if "audio" in m.get("realtimeInput", {})]
        server.release()
        await answer_seeds(host, now, tracker, [1])
        await until(lambda: track.regrounds == 1)


LOUD = (np.sin(np.arange(320) / 3) * 8000).astype("<i2").tobytes()  # 20 ms of voiced audio


def fallbacks(embodied):
    return [e["reason"] for e in embodied.trace.events if e["kind"] == "audio_fallback"]


async def test_continuous_speech_before_a_due_reground_cannot_hold_ers_socket():
    """E1a, Codex's scenario (audio arm): speech starts 2 s after grounding, before the
    3 s re-ground is due. An audio turn opened then holds ER's one socket for the whole
    utterance (up to 20 s) and nothing pre-empts it, so the track gave up at 8 s. While a
    track is live the words now go by transcript, and [TRACKING] keeps its cadence."""
    now, kinds, tracker = [100.0], [], FakeTracker()
    server = Server(talk_responder(kinds))
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, arm="audio", reground_s=3.0,
                                                          track_s=8.0)) as (host, _a, motion, _c):
        embodied = host.embodied
        track = await admitted(host, motion, now, tracker, server)
        await until(lambda: embodied.session.idle)
        grounded, seeded = track.er_grounded, [1]
        await feed(host, now, tracker, 2.0)
        sent = len(server.wire.sent)
        for step in range(75):  # 15 s of continuous speech, 0.2 s at a time
            cover_poses(host, now, .2)
            for _ in range(10):
                host.ingest_audio(LOUD, captured_at=now[0])
            if step % 3 == 0:
                fresh_frame(host, now)
            tracker.emit("point", embodied._track.tid, point=point(now))
            await asyncio.sleep(.02)
            await answer_seeds(host, now, tracker, seeded)
            if embodied._track is None:
                break
        assert embodied.segmenter.active is not None  # one utterance, still going
        assert embodied._track is track and now[0] - grounded > 15, list(embodied.trace.events)[-3:]
        assert fallbacks(embodied) == ["tracking"] and embodied._audio_request is None
        assert not [m for m in server.wire.sent[sent:] if "audio" in m.get("realtimeInput", {})]
        assert asked(server) >= 4 and track.regrounds >= 4  # about every 3 s, through the speech


async def test_audio_turns_resume_once_no_track_is_live():
    now, kinds, tracker = [100.0], [], FakeTracker()
    server = Server(talk_responder(kinds))
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, arm="audio", reground_s=3.0)) as (
            host, _a, motion, _c):
        embodied = host.embodied
        await admitted(host, motion, now, tracker, server)
        await until(lambda: embodied.session.idle)
        embodied._finish_track("test")
        for _ in range(10):
            host.ingest_audio(LOUD, captured_at=now[0])
        assert fallbacks(embodied) == [] and embodied._audio_request is not None


async def test_a_waiting_spoken_request_goes_after_at_most_one_reground_through_a_long_track():
    """E1b: ER turns (2 s) longer than reground_s (1.5 s), with the check's seed catching up
    0.4 s after ER answers, leave a timed re-ground due at every idle moment. Each one went
    ahead of the waiting spoken request and restarted its wait, until its frames aged out.
    Now at most one re-ground goes ahead of it, and the p95 wait stays about two turns."""
    turn, catchup, gaps = 2.0, .4, (3.7, 4.4, 5.1)  # talk lands in every phase of the turns
    now, kinds, tracker = [100.0], [], FakeTracker()
    server = Server(talk_responder(kinds))
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, reground_s=1.5, track_s=8.0)) as (
            host, _a, motion, _c):
        embodied = host.embodied
        track = await admitted(host, motion, now, tracker, server)
        await until(lambda: embodied.session.idle)
        server.hold = True
        started, held_since, seen, said, next_talk = now[0], None, {1: None}, 0, now[0]
        while now[0] - started < 26 and embodied._track is track:
            cover_poses(host, now, .2)
            if now[0] >= next_talk:
                said += 1
                say(host, f"and here is another thing, number {said}", live_id=f"e:0:u:{said + 1}")
                next_talk += gaps[said % len(gaps)]
            fresh_frame(host, now)
            tracker.emit("point", embodied._track.tid, point=point(now))
            await asyncio.sleep(.02)
            if server.held and held_since is None:
                held_since = now[0]
            if held_since is not None and now[0] - held_since >= turn - 1e-6:
                server.release()  # ER answers after `turn` seconds
                held_since = None
                await asyncio.sleep(.02)
            for tid, _at, y, x in tracker.seeds:
                if tid not in seen:
                    seen[tid] = now[0]
                elif seen[tid] is not None and now[0] - seen[tid] >= catchup - 1e-6:
                    tracker.emit("seeded", tid, point=point(now, y, x))
                    seen[tid] = None
        assert embodied._track is track and now[0] - started >= 26
        spoken = [e for e in embodied._ledger.values() if e.request.kind == "utterance" and e.request.created_at >= started]
        sent = sorted(e.sent_at - e.request.created_at for e in spoken if e.sent_at is not None)
        checks = [e["t"] for e in embodied.trace.events if e["kind"] == "request" and e["request_kind"] == "regrounding"]
        ahead = [sum(e.request.created_at < t < e.sent_at for t in checks) for e in spoken if e.sent_at is not None]
        assert len(spoken) == said and len(sent) >= said - 1  # every request went, bar one still waiting
        assert max(ahead) == 1 and sum(ahead) >= 2  # one check went ahead, at times; never two
        assert sent[math.ceil(.95 * len(sent)) - 1] <= 2 * turn + .6  # p95: one turn in flight, one check
        assert embodied.counts["expired_pending"] == 0 and embodied.counts["replaced"] == 0
        assert kinds.count("tracking") >= 5  # the checks kept going too


async def test_an_unsure_reground_never_goes_ahead_of_a_waiting_spoken_request():
    now, kinds, tracker = [100.0], [], FakeTracker()
    server = Server(talk_responder(kinds))
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, reground_s=0)) as (
            host, _a, motion, _c):
        embodied = host.embodied
        await admitted(host, motion, now, tracker, server)
        await until(lambda: embodied.session.idle)
        await feed(host, now, tracker, 1.2)
        for _ in range(3):  # the tracker is unsure: an early check would be due
            cover_poses(host, now, .2)
            tracker.emit("point", embodied._track.tid, point=point(now, score=.2))
            await asyncio.sleep(.02)
        assert embodied._reground_due(now[0]) == "unsure"
        server.hold = True
        fresh_frame(host, now)
        say(host, "what is that", live_id="e:0:u:2")
        await until(lambda: server.held)
        assert kinds[-1] == "spoken" and asked(server) == 0


# ----- reach: never drive the head into the body shell (2026-09-27 stage B, sweep, audition) -----
#
# Every contact below is in COMMANDED units: what the writer sent when the head met the
# shell. The servos hold the head 2.3-5.8 deg further down than commanded and up to 8 deg
# behind in yaw, so the envelope (reachy_reach) is expressed in commanded units too.
SWEEP_CONTACTS = ((45.5, 10.0), (-45.5, 10.0), (34.5, 15.0), (-34.5, 15.0), (25.5, 20.0))  # yaw, pitch
STAGE_B_CONTACT = (50.0, 19.8)
SWEEP_FREE = ((0.0, 0.0), (0.0, 5.0), (0.0, 10.0), (0.0, 15.0))  # measured 7.8+ mm from the shell


def test_reach_envelope_excludes_every_commanded_contact_and_shrinks_as_the_head_looks_down():
    from loopy.motion.expression import CLAMP, reach_yaw, reachable

    for yaw, pitch in (*SWEEP_CONTACTS, STAGE_B_CONTACT):
        assert not reachable(yaw, pitch), (yaw, pitch)
        assert reach_yaw(pitch) < abs(yaw) - 10  # well inside, not at, where the head met the shell
    assert all(reachable(yaw, pitch) for yaw, pitch in SWEEP_FREE)
    samples = [reach_yaw(p) for p in np.arange(-10, 20, .5)]
    assert all(b <= a + 1e-9 for a, b in zip(samples, samples[1:], strict=False))
    # Level: the worst case of up to 6 deg of sag, 0.7-3 mm lower, 0-6 mm back and 7 deg of yaw
    # backlash either way (the table since 2026-09-28); the rim is ~45 deg out.
    assert 18 < reach_yaw(0) < 21
    # Looking up the head sits up to 14 deg higher than commanded (the worst-case rise, from every
    # recorded session): the back rim closes straight ahead past about -14 deg commanded, and a
    # degree below that the head turns further than level.
    from loopy.motion.reach import PITCH_UP_REACH
    assert -15 < PITCH_UP_REACH < -13 and reachable(0, PITCH_UP_REACH)
    assert all(reach_yaw(p) == 0 and not reachable(0, p) for p in (-CLAMP["pitch"], -25, -20, -15))
    assert reach_yaw(-12) > reach_yaw(-10) > 35 > reach_yaw(0)


def test_a_gaze_up_and_out_gives_up_a_little_pitch_at_the_limit_not_all_its_yaw():
    """Straight ahead the back rim closes looking up at PITCH_UP_REACH, but turned it closes within a
    degree of that (reach 0 at -14.3, 35 at -13.5): a face up and to the side keeps its yaw."""
    from loopy.motion.reach import PITCH_UP_REACH, UP_EASE_DEG, reach_clamp, reachable

    assert reach_clamp(0, -20) == (0, pytest.approx(PITCH_UP_REACH))
    for want in (15, 30, -30):
        yaw, pitch = reach_clamp(want, -25)
        assert yaw == want and PITCH_UP_REACH < pitch < PITCH_UP_REACH + 1 and reachable(yaw, pitch)
    yaw, pitch = reach_clamp(60, -25)  # beyond any reach: as far out as the head turns, a little lower
    assert 35 < yaw < 45 and PITCH_UP_REACH < pitch < PITCH_UP_REACH + UP_EASE_DEG and reachable(yaw, pitch)
    assert reach_clamp(30, -8) == (30, -8)  # inside the reach: untouched


def test_pitch_down_is_capped_in_commanded_degrees_below_the_lowest_contact():
    from loopy.motion.expression import PITCH_DOWN_MAX, reach_clamp, reachable
    from loopy.motion.reach import PITCH_REACH

    assert PITCH_DOWN_MAX == 17
    # Worst-case sag (6 deg) brings the chin within 3 mm of the front rim above ~16.3 deg
    # commanded, so the table caps a straight look down below the hard cap.
    assert 16 < PITCH_REACH < PITCH_DOWN_MAX
    # At the cap the sweep measured 2.6-3.8 deg of extra sag: the head stays >= 2.1 deg
    # above the lowest contact seen (22.9 deg measured, audition, z -13 mm).
    assert PITCH_DOWN_MAX + 3.8 <= 22.9 - 2.0
    for pitch, yaw in ((28.9, -2.2), (22.9, -8.2), (24.6, -15.6), (20.0, 0.0)):
        assert not reachable(yaw, pitch) and reach_clamp(yaw, pitch)[1] == PITCH_REACH
    assert reachable(-2.5, 12.1) and reachable(0, PITCH_REACH) and not reachable(0, PITCH_DOWN_MAX)


def test_full_pose_envelope_clamps_the_audition_hits_and_leaves_loopy_s_poses_alone():
    from loopy.motion.expression import POSES
    from loopy.motion.reach import (
        CLEARANCE_MM,
        head_clearance,
        pose_clamp,
        pose_clear,
        reach_yaw,
    )

    # Commanded poses (roll, pitch, yaw, body, x, y, z) from the clips the user said hit
    # (audition 2026-09-27 #2 look_down_table, #4 glance_aside, #13 shy_duck) and from the
    # first run, where the head jammed on the shell for clips 5-15.
    hits = ((1, 25, -6, 0, .001, 0, -.003), (4, 26, -36, 0, 0, 0, -.012),
            (1, 27, -23, 0, .004, 0, -.005), (20, 30, -41, 0, 0, 0, -.012))
    for pose in hits:
        assert not pose_clear(*pose)
        clamped = pose_clamp(*pose)
        assert pose_clear(clamped[0], clamped[1], clamped[2], pose[3], *clamped[3:])
    # Roll alone matters: the no_shake clip rolled 18-21 deg with the head lowered 4-5 mm.
    assert head_clearance(18, -2, 12, 0, .008, 0, -.004) < CLEARANCE_MM
    # Loopy's own hold poses are clear on a straight gaze, except sulk, which turned 25 deg
    # while lowered, watch (pitch 18) and dream (looking up 16 deg and lowered 4 mm: the head may
    # sit 14 deg higher, on the back rim). Sulk loses all its droop and keeps what turn the level
    # reach allows; dream loses its droop and looks up only as far as the looking-up limit.
    for name, spec in POSES.items():
        o = spec.offsets
        clear = pose_clear(o.roll, o.pitch, o.yaw, o.body, o.x, o.y, o.z)
        assert clear == (name not in ("sulk", "watch", "dream")), name
    o = POSES["sulk"].offsets
    roll, pitch, yaw, x, y, z = pose_clamp(o.roll, o.pitch, o.yaw, o.body, o.x, o.y, o.z)
    assert pitch == 0 and z == 0 and 0 < yaw < o.yaw
    assert yaw == pytest.approx(reach_yaw(0), abs=.1)
    o = POSES["dream"].offsets
    roll, pitch, yaw, x, y, z = pose_clamp(o.roll, o.pitch, o.yaw, o.body, o.x, o.y, o.z)
    assert pose_clear(roll, pitch, yaw, o.body, x, y, z)
    from loopy.motion.reach import PITCH_UP_REACH
    assert pitch == pytest.approx(PITCH_UP_REACH) and z == 0


def test_the_writer_keeps_every_command_clear_of_the_shell_and_still_arrives():
    from loopy.motion.expression import FIELDS, Offsets, PoseSpec
    from loopy.motion.reach import pose_clamp, pose_clear

    rng = np.random.default_rng(4)
    motion = Motion(track=False, sway=False, expressiveness=0.0)
    motion.step(10.0, DT)
    for _ in range(50):
        motion.step(motion.now + DT, DT)
    motion.expression.hold_offsets(Offsets(*(getattr(motion.pose, f) for f in FIELDS)), motion.now)  # absolute
    moved = 0.0
    for k in range(40):  # snap between random CLAMP-corner goals, like a take would
        goal = Offsets(roll=rng.uniform(-20, 20), pitch=rng.uniform(-30, 30), yaw=rng.uniform(-50, 50),
                       x=rng.uniform(-.012, .012), y=rng.uniform(-.012, .012), z=rng.uniform(-.012, .012))
        motion.expression.player.goto(PoseSpec(f"random-{k}", goal, .3, True), motion.now)
        start = motion.pose
        for _ in range(150):
            p = motion.step(motion.now + DT, DT)
            assert pose_clear(p.roll, p.pitch, p.yaw, p.body, p.x, p.y, p.z)
        moved = max(moved, abs(p.yaw - start.yaw))
        # No deadlock on the way: it arrives at the clear version of the goal.
        want = pose_clamp(goal.roll, goal.pitch, goal.yaw, p.body, goal.x, goal.y, goal.z)
        assert np.allclose((p.roll, p.pitch, p.yaw), want[:3], atol=.5)
        assert np.allclose((p.x, p.y, p.z), want[3:], atol=5e-4)
    assert moved > 20  # the head really went places


@pytest.mark.parametrize("path", ["look_down", "look_at", "track"])
def test_no_writer_path_commands_the_head_past_the_pitch_down_cap(path):
    from loopy.motion.expression import PITCH_DOWN_MAX
    from loopy.motion.reach import pose_clear

    motion, permitted = track_face(0)
    effect = er_look("deep")
    permitted.add(effect.id)
    if path == "look_down":
        assert motion.submit("look_down", 30) == "Queued look_down."
    elif path == "look_at":
        assert motion.look_at(-2, 28.9, effect=effect, ttl=3) == "Queued look_at."
    else:
        effect = admit_track(motion, permitted, yaw=-2, pitch=28.9, ident="deep-track")
    poses = []
    for _ in range(150):
        if path == "track":
            motion.update_track(effect, -2, 28.9, motion.now)
        poses += follow(motion, 1, 0)
    assert max(p.pitch for p in poses) <= PITCH_DOWN_MAX + 1e-9
    # It still looks down, as deep as the shell envelope allows at that pose (the table, not
    # the hard cap, governs looking down now).
    end = poses[-1]
    floor = max(p for p in np.arange(0, PITCH_DOWN_MAX + .01, .05)
                if pose_clear(end.roll, p, end.yaw, end.body, end.x, end.y, end.z))
    assert floor > 14 and max(p.pitch for p in poses) > floor - .5
    motion.submit("look_up", 30)
    up = follow(motion, 150, 0)
    # Looking up is capped by the shell too, not by the pitch-down cap: the worst case lets the head
    # sit 14 deg higher than commanded, so straight up stops at the back-rim limit.
    from loopy.motion.reach import PITCH_UP_REACH
    assert min(p.pitch for p in up) == pytest.approx(PITCH_UP_REACH, abs=.3)


def test_a_track_toward_yaw_57_pitch_20_stays_in_reach_and_never_trips_the_tracking_fault():
    """Stage B: the tracker followed the seal to yaw 57 / pitch 20. Motion clamped
    to yaw 50, the head stopped at yaw 31 and the 19 deg gap faulted motion."""
    from loopy.motion.expression import PITCH_DOWN_MAX, reach_yaw, reachable
    from loopy.motion.motion import head_error_deg
    from loopy.motion.reach import CLEARANCE_MM, head_clearance

    motion, permitted = track_face(10)
    effect = admit_track(motion, permitted, yaw=20, pitch=10)
    worst = 0.0
    for i in range(300):  # 6 s: the object drifts out to yaw 57, pitch 20, and stays there
        assert motion.update_track(effect, min(57.0, 20 + .5 * i), min(20.0, 10 + .2 * i), motion.now)
        pose = follow(motion, 1, 10)[-1]
        assert reachable(pose.yaw, pose.pitch, pose.body) and motion.tracking_object
        # Free of the shell, the head only sags (<= 5.8 deg) and lags in yaw (<= 8 deg, sweep).
        measured = {"roll": 0.0, "pitch": np.radians(pose.pitch + 5.8), "yaw": np.radians(pose.yaw - 8)}
        worst = max(worst, head_error_deg(pose, measured))
    assert worst < 15.0  # loopy_app's head tracking fault threshold (3 misses above 15 deg)
    assert motion.pose.yaw == pytest.approx(reach_yaw(PITCH_DOWN_MAX), abs=1)  # held at the edge
    # As deep as the shell allows: the track is clamped for a level head, and the idle roll
    # (~3 deg toward the turn) costs the writer ~1.5 deg of pitch there.
    assert PITCH_DOWN_MAX - 2 < motion.pose.pitch <= PITCH_DOWN_MAX
    p = motion.pose
    assert head_clearance(p.roll, p.pitch, p.yaw, p.body, p.x, p.y, p.z) == pytest.approx(CLEARANCE_MM, abs=.05)


def test_the_writer_never_pitches_down_into_the_shell_from_a_wide_yaw():
    from loopy.motion.expression import reach_yaw
    from loopy.motion.reach import pose_clear

    motion, permitted = track_face(10)
    effect = admit_track(motion, permitted, yaw=45, pitch=0)
    for _ in range(150):
        motion.update_track(effect, 45, 0, motion.now)
        follow(motion, 1, 10)
    assert motion.pose.yaw == pytest.approx(reach_yaw(0), abs=1)  # level reach, not 45
    for _ in range(150):  # then the object drops: down 25 deg at the same yaw
        motion.update_track(effect, 45, 25, motion.now)
        pose = follow(motion, 1, 10)[-1]
        assert pose_clear(pose.roll, pose.pitch, pose.yaw, pose.body, pose.x, pose.y, pose.z)
    assert motion.pose.pitch > 10  # it did look down, with the yaw brought in


async def test_a_tracked_point_beyond_reach_holds_the_edge_then_ends_out_of_reach():
    from loopy.motion.expression import reachable

    now, server, tracker = [100.0], Server(responder()), FakeTracker()
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, reground_s=0)) as (
            host, _a, motion, _c):
        await admitted(host, motion, now, tracker, server)
        target = motion._track_target
        host.embodied._gaze = lambda _point: (57.0, 20.0)  # stage B: inside the old 60/35 box
        for _ in range(4):
            cover_poses(host, now, .2)
            tracker.emit("point", 1, point=point(now))
            await asyncio.sleep(.03)
        await until(lambda: host.embodied._track is None)
        assert host.embodied.trace.events[-1]["reason"] == "out_of_reach"
        assert motion._track_target in (None, target)  # nothing beyond reach reached the writer
        assert target is None or reachable(target.yaw, target.pitch)


async def test_a_tracked_point_below_the_pitch_down_cap_ends_out_of_reach():
    now, server, tracker = [100.0], Server(responder()), FakeTracker()
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, reground_s=0)) as (
            host, _a, motion, _c):
        await admitted(host, motion, now, tracker, server)
        host.embodied._gaze = lambda _point: (-2.0, 25.0)  # straight ahead, down onto the table
        for _ in range(4):
            cover_poses(host, now, .2)
            tracker.emit("point", 1, point=point(now))
            await asyncio.sleep(.03)
        await until(lambda: host.embodied._track is None)
        assert host.embodied.trace.events[-1]["reason"] == "out_of_reach"


def test_a_one_shot_look_beyond_reach_is_rejected():
    ref = FrameRef(7, "f7", 10.0, 640, 360, (0.0, 20.0, 40.0, 0.0, 0, 0, 0, 0, 0), "commanded_target", 10.01)
    request = ErRequest("r1", "utterance", "transcript", Scope(1, 0), 1, 9.0, 20.0, "u", 1, True, None, (ref,), ())
    poses = PoseHistory()
    for i in range(100):
        poses.sample(9.0 + i * .02, 0.0, 20.0, 40.0)
    from loopy.perception.fusion import validate_look
    look = validate_look(request, {"frame": 7, "y": 500, "x": 500}, now=10.5, poses=poses,
                         calibration=Calibration.pinhole(), policy=GeometryPolicy())
    assert look.status == "rejected" and look.reason == "out_of_reach"  # yaw 40 at pitch 20
    # Level, yaw 25 is past the envelope too now (worst-case reach ~19); yaw 15 is still a look.
    for yaw, status in ((25.0, "rejected"), (15.0, "commanded")):
        level = FrameRef(7, "f7", 10.0, 640, 360, (0.0, 0.0, yaw, 0.0, 0, 0, 0, 0, 0), "commanded_target", 10.01)
        poses = PoseHistory()
        for i in range(100):
            poses.sample(11.0 + i * .02, 0.0, 0.0, yaw)
        request = ErRequest("r2", "utterance", "transcript", Scope(1, 0), 1, 11.0, 20.0, "u", 1, True, None,
                            (replace(level, captured_at=12.0, received_at=12.01),), ())
        assert validate_look(request, {"frame": 7, "y": 500, "x": 500}, now=12.5, poses=poses,
                             calibration=Calibration.pinhole(), policy=GeometryPolicy()).status == status, yaw


def test_setup_names_tracking_only_when_it_is_on():
    plain = setup_message(ErConfig(paid_tier=True), None)["setup"]
    tracked = setup_message(ErConfig(paid_tier=True, track=True), None)["setup"]
    assert TRACK_SYSTEM not in plain["systemInstruction"]["parts"][0]["text"]
    assert tracked["systemInstruction"]["parts"][0]["text"].endswith(TRACK_SYSTEM)
    assert "follows that thing" in json.dumps(tracked["tools"]) and "follows" not in json.dumps(plain["tools"])
    with pytest.raises(ValueError):
        ErConfig(paid_tier=True, track=True, track_s=40)


def test_embodied_ignores_a_tracker_unless_tracking_is_configured():
    host = SimpleNamespace(snapshot=None)
    embodied = Embodied(host, None, None, None, None, config=ErConfig(paid_tier=True), calibration=None,
                        tracker=FakeTracker())
    assert embodied.tracker is None


# ----- Live prompt: ER owns object-directed looks -----------------------------


def test_live_prompt_leaves_object_looks_to_er_only_when_asked():
    from loopy.prompts import SessionCaps, compose_gemini
    from loopy.prompts.body import OBJECT_LOOKS

    default = compose_gemini(SessionCaps())
    owned = compose_gemini(SessionCaps(object_looks=True))
    assert OBJECT_LOOKS not in default.system_instruction
    assert OBJECT_LOOKS in owned.system_instruction
    description = next(f['description'] for t in owned.tools for f in t.get('functionDeclarations', [])
                       if f['name'] == 'move_view')
    assert 'Right/up positive' in description
    assert 'intentional move_view takes priority' in OBJECT_LOOKS
    assert OBJECT_LOOKS not in compose_gemini(SessionCaps(motion=False, object_looks=True)).system_instruction
    assert "Loopy" not in OBJECT_LOOKS and "takes priority" in OBJECT_LOOKS.replace("\n", " ")


async def test_gemini_setup_carries_the_object_looks_text_from_config():
    from loopy.prompts.body import OBJECT_LOOKS
    from loopy.providers.gemini_runtime import GeminiConfig
    from tests.test_gemini_runtime import rig as gemini_rig

    async with gemini_rig(config=GeminiConfig(er_looks=True)) as (_runtime, _provider, socket, _outputs, _hub):
        await until(lambda: socket.sent)
        assert OBJECT_LOOKS in socket.sent[0]["setup"]["systemInstruction"]["parts"][0]["text"]
    async with gemini_rig(config=GeminiConfig()) as (_runtime, _provider, socket, _outputs, _hub):
        await until(lambda: socket.sent)
        assert OBJECT_LOOKS not in socket.sent[0]["setup"]["systemInstruction"]["parts"][0]["text"]


# ----- app flags --------------------------------------------------------------


@pytest.mark.parametrize("argv, message", [
    (["--er-track", "on"], "--er shadow or on"),
    (["--er", "on", "--er-paid-tier", "--behavior", "off", "--er-track", "on", "--no-face-tracking"], "15 fps"),
    (["--er", "on", "--er-paid-tier", "--behavior", "off", "--er-track", "on", "--er-track-seconds", "0"], "1 to 30"),
    (["--er", "on", "--er-paid-tier", "--behavior", "off", "--er-track", "on", "--er-reground", ".5"], "0 or 1"),
])
def test_er_track_flag_validation(argv, message):
    import loopy.runtime.app as loopy_app

    with pytest.raises(ValueError, match=message):
        loopy_app.validate_args(loopy_app.parser().parse_args(argv))


def test_er_track_is_off_by_default_and_reaches_er_and_live_when_on():
    import loopy.runtime.app as loopy_app

    args = loopy_app.parser().parse_args([])
    assert args.er_track == "off"
    args = loopy_app.parser().parse_args(["--er", "on", "--er-paid-tier", "--behavior", "off", "--er-track", "on",
                                          "--er-track-seconds", "6", "--er-reground", "2"])
    loopy_app.validate_args(args)
    tracker = FakeTracker()
    runtime = SimpleNamespace(snapshot=SimpleNamespace(state=State.ASLEEP))
    host = SimpleNamespace(runtime=runtime, outputs=None, hub=None, motion=None, provider=None)
    embodied = loopy_app.embodied_factory(args, "unused", None, tracker=tracker)(host)
    assert embodied.tracker is tracker and embodied.config.track
    assert embodied.config.track_s == 6 and embodied.config.reground_s == 2


async def test_camera_capture_offers_each_frame_to_extra_consumers():
    import loopy.devices.devices as loopy_devices
    from loopy.contracts.observations import ObservationHub

    class Media:
        def __init__(self):
            self.count = 0

        def get_frame(self):
            self.count += 1
            return np.zeros((72, 128, 3), np.uint8)

    class Consumer:
        def __init__(self):
            self.offers = []

        def offer_frame(self, frame, *, received_at, sequence):
            self.offers.append((sequence, received_at, frame.flags.writeable))

    consumer = Consumer()
    hub = ObservationHub()
    motion = SimpleNamespace(pose=SimpleNamespace(**dict.fromkeys(POSE_FIELDS, 0.0),
                                                  __dataclass_fields__=dict.fromkeys(POSE_FIELDS)))
    task = asyncio.create_task(loopy_devices.camera_capture(Media(), hub, motion, fps=200, video_enabled=False,
                                                            consumers=(consumer,)))
    try:
        await until(lambda: len(consumer.offers) >= 3)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert [o[0] for o in consumer.offers[:3]] == [1, 2, 3] and not any(o[2] for o in consumer.offers)


@pytest.mark.parametrize("case", ["screen", "interrupt", "mixed", "other", "stale", "duplicate"])
async def test_play_text_point_needs_a_single_finished_named_gaze_turn(case):
    now, server, tracker = [100.], Server(hold=True), FakeTracker()
    build = factory(server, now, tracker, find_again=True, decided=(False,), transcript_source="gpt_live")
    async with rig(clock=lambda: now[0], embodied=build) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        video = publish_frame(host, now, quiet=False)
        now[0] += .2
        text = "Can you find and look at, um, the laptop screen?"
        host.observe_provider("user_text", utterance="e:0:a:0", at=0, text=text,
                              user_id=1, user_utterance="e:0:u:1", provisional=False, status="complete", body_claimed=False)
        await until(lambda: server.held)
        wire = server.wire
        parts = wire.turns()[0]["turns"][0]["parts"]
        assert parts[-1]["text"].startswith("[TARGET] Locate the laptop screen")
        proposal = dict(frame=video.sequence + int(case == "stale"), label="finger" if case == "other" else "screen",
                     x=250, y=380)
        raw = json.dumps(proposal)
        if case == "duplicate":
            raw = raw[:-1] + ', "x": 50}'
        for fragment in ("```json\n", raw, "\n```"):
            wire.push({"serverContent": {"outputTranscription": {"text": fragment}}})
        if case == "mixed":
            wire.push({"toolCall": {"functionCalls": [{"id": "real", "name": "ack", "args": {}}]}})
        else:
            wire.push({"serverContent": {"turnComplete": True, "interrupted": case == "interrupt"}})
        await until(lambda: host.embodied.session.idle)
        assert len(responses(wire)) == int(case == "mixed")
        if case == "screen":
            assert len(tracker.seeds) == 1
            cover_poses(host, now)
            tracker.emit("seeded", 1, point=point(now, y=380, x=250))
            await until(lambda: host.embodied._track is not None)
            assert tracker.promoted == [1] and host.embodied._track.label == "screen"
        else:
            assert not tracker.seeds


async def test_gpt_chatter_never_assigns_a_person_to_the_object_tracker():
    now, server, tracker = [100.], Server(responder()), FakeTracker()
    build = factory(server, now, tracker, find_again=True, transcript_source="gpt_live")
    async with rig(clock=lambda: now[0], embodied=build) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        publish_frame(host, now, quiet=True)
        er = host.embodied
        for i, words in enumerate(("Okay, um", "Loopy", "That's my screen", "Look at me.", "Hello",
                                   "I can't see you, face me properly.", "Turn left and come back.")):
            er.on_live("user_text", utterance="a", at=now[0], user_utterance=f"u:{i}",
                       provisional=False, body_claimed=False, text=words, status="complete")
            er.tick()
            assert not er._search and not er._pending and not er._track
        assert not er.counts["requests"]


async def test_late_retry_cannot_bypass_the_color_check_by_outliving_the_camera_frame():
    now, server, tracker = [100.], Server(hold=True), FakeTracker()
    build = factory(server, now, tracker, find_again=True, transcript_source="gpt_live")
    async with rig(clock=lambda: now[0], embodied=build) as (host, _a, motion, _c):
        await engaged(host, motion, now)
        er = host.embodied
        raw = publish_frame(host, now, quiet=False)
        host.hub.hud_mode = "on"
        assert host.hub.publish_hud(raw, b"dashboard", "motion panel")
        er.on_live("user_text", utterance="a", at=now[0], user_utterance="u:23", provisional=False,
                   status="complete", body_claimed=False, text="Follow the red ball with the white star.")
        request = er._pending[0]
        original = er.rings.latest('frame')
        assert original.jpeg == raw.jpeg and original.camera_rect is None
        args = dict(frame=raw.sequence, label="red ball", x=570, y=374)
        assert er._camera_point(request, args)[1].reason == 'no_visual_match'
        for i in range(1, 26):
            er.rings.publish(replace(original, id=f"later-{i}", sequence=raw.sequence+i))
            if i == 12:
                assert er._camera_point(request, args)[1].reason == 'no_visual_match'
        assert er._camera_point(request, args)[1].reason == 'expired_frame'
        assert not tracker.seeds


@pytest.mark.parametrize("source", ["gpt_live", "gemini_live_1"])
async def test_first_screen_request_releases_old_track_searches_and_requires_a_matching_fresh_point(source):
    now, tracker = [100.0], FakeTracker()
    def locate(message):
        turns = message["clientContent"]["turns"][0]["parts"]
        if not turns[-1]["text"].startswith("[TARGET]"):
            return responder()(message)
        if len(server.wire.turns()) == 2:
            return [('ack', {})]
        [(name, point)] = responder()(message)
        return [(name, dict(point, label="screen"))]
    server = Server(locate)
    build = factory(server, now, tracker, find_again=True, transcript_source=source)
    async with rig(clock=lambda: now[0], embodied=build) as (host, _a, motion, _c):
        old = await admitted(host, motion, now, tracker, server)
        er = host.embodied
        await until(lambda: er.session.idle)
        cover_poses(host, now)
        fresh_frame(host, now)
        er.on_live("user_text", utterance="a", at=now[0], user_utterance="u:23", provisional=False,
                   status="complete", tool_routed=True, text="Okay, can you try to find and look at the laptop screen?")
        assert "u:23" in er._live_map and not er._pending
        assert er._track and host.runtime.permits(old.effect)
        assert er.find_object("u:23", "the laptop screen")["accepted"]
        assert not er._track and not host.runtime.permits(old.effect)
        assert er.object_evidence() == {"label": "the laptop screen", "state": "searching"}
        proposal = dict(frame=er._pending[0].frames[-1].tag, label="person", x=300, y=400)
        assert er._camera_point(er._pending[0], proposal)[1].reason == 'target_mismatch'
        await until(lambda: len(responses(server.wire)) == 2 and er.session.idle)
        cover_poses(host, now, 1.)
        await until(lambda: er._search and er._search.looking)
        assert not er._track and er._held
        cover_poses(host, now, 2.6)
        frame = fresh_frame(host, now)
        await until(lambda: len(tracker.seeds) == 2)
        assert tracker.seeds[-1][1] == frame.captured_at
        cover_poses(host, now)
        tracker.emit('seeded', 2, point=point(now))
        await until(lambda: er._track is not None)
        assert er._track.label == "screen" and not er._search
        assert er._object.label == "screen"


async def test_play_search_returns_to_last_bearing_and_only_tracks_a_new_seed():
    now, server, tracker = [100.0], Server(responder()), FakeTracker()
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, find_again=True)) as (
            host, _a, motion, _c):
        first = await admitted(host, motion, now, tracker, server)
        er = host.embodied
        await until(lambda: er.session.idle)
        assert er._object.label == 'seal pup'
        assert er.object_evidence() == {'state': 'tracking', 'label': 'seal pup'}
        assert er._object.requested('where is the seal now')
        assert er._object.requested('find it again')
        assert er._object.requested('Look for that same one, please.')
        assert not er._object.requested('Follow the red ball on the seal pup.')
        assert not er._object.requested('Can you find the same ball again?')
        assert not er._object.requested('please don t follow it')
        assert not er._object.requested('look at the laptop')
        request = er._ledger[first.request].request
        candidate = dict(frame=request.frames[-1].tag, x=650, y=500)
        for direction in ('left_side', 'right_side'):
            point_args, rejection = er._camera_point(request, dict(candidate, label=direction))
            assert point_args is None and rejection.reason == 'object_required'
        tracker.emit('ended', first.tid, reason='lost')
        await until(lambda: er._track is None)
        assert er._search
        assert er.object_evidence() == {'state': 'searching', 'label': 'seal pup'}
        point_args, rejection = er._camera_point(request, dict(candidate, label='laptop_screen'))
        assert point_args is None and rejection.reason == 'target_mismatch'
        assert er._object.label == 'seal pup'
        cover_poses(host, now, 1.)
        await until(lambda: er._search and er._search.looking)
        assert er._track is None
        for _ in range(62):
            motion.step(motion.now + .02, .02)
        cover_poses(host, now, 1.3)
        fresh_frame(host, now)
        await until(lambda: len(tracker.seeds) == 2)
        assert er._track is None
        cover_poses(host, now, .05)
        tracker.emit('seeded', 2, point=point(now, 520, 380))
        await until(lambda: tracker.promoted == [1, 2])
        assert er._track.effect.id != first.effect.id
        assert er._search is None
        assert er.object_evidence()['state'] == 'tracking'
        er.stop('sleep')
        assert er._object is er._search is None
        assert er.object_evidence() is None


async def test_tracking_keeps_the_spoken_noun_through_a_visual_refresh():
    now, tracker = [100.0], FakeTracker()
    def answer(message):
        [(name, point)] = responder()(message)
        return [(name, dict(point, label='toy seal on desk'))]
    server = Server(answer)
    # The fresh matched seed can begin following before a long spoken answer.
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, find_again=True,
                                                         decided=(False,), reground_s=1)) as (host, _a, motion, _c):
        await admitted(host, motion, now, tracker, server)
        er = host.embodied
        assert er._object.requested('Where is the pup?')
        assert not er._object.requested('Find my desk.')
        await until(lambda: er.session.idle)
        await feed(host, now, tracker, 1.2)
        fresh_frame(host, now)
        await until(lambda: len(tracker.seeds) == 2)
        cover_poses(host, now, .05)
        tracker.emit('seeded', 2, point=point(now))
        await until(lambda: tracker.promoted == [1, 2])
        assert er._object.requested('Can you find the same pup again?')
        assert not er._object.requested('Find my desk.')


async def test_new_explicit_search_can_turn_before_the_spoken_reply_and_yields_to_new_speech():
    now, tracker, decided = [100.0], FakeTracker(), [True]
    server = Server(lambda message: responder()(message) if decided[0] else [('ack', {})])
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, find_again=True,
                                                         decided=decided)) as (host, _a, motion, _c):
        first = await admitted(host, motion, now, tracker, server)
        er = host.embodied
        await until(lambda: er.session.idle)
        tracker.emit('ended', first.tid, reason='lost')
        await until(lambda: er._track is None)
        decided[0] = False
        cover_poses(host, now, 1.)
        er._search_tick(er.session, now[0])
        assert er._search and not er._search.looking  # automatic loss still waits
        fresh_frame(host, now)
        say(host, 'Please find that same seal pup again.', live_id='e:0:u:2')
        await until(lambda: len(responses(server.wire)) == 2 and er.session.idle)
        cover_poses(host, now, 1.)
        await until(lambda: er._search and er._search.looking)
        assert er._track is None and tracker.promoted == [1]
        assert not er._object.direct_request('Where is the seal pup?')
        assert not er._object.direct_request('Find it and nod twice.')
        assert not er._object.direct_request('“Find the seal pup”')
        assert er._object.direct_request(' Loopy . Follow the seal pup .')
        assert not er._object.direct_request('Loopy. Follow the seal pup. Turn left.')
        er._utterance_event('onset', 'next', now[0], now[0])
        assert er._search is er._held is None


async def test_explicit_gpt_search_survives_energy_bursts_but_yields_on_first_new_word():
    now, tracker, decided = [100.0], FakeTracker(), [True]
    server = Server(lambda message: responder()(message) if decided[0] else [('ack', {})])
    async with rig(clock=lambda: now[0], embodied=factory(
            server, now, tracker, find_again=True, transcript_source="gpt_live",
            decided=decided)) as (host, _a, motion, _c):
        await admitted(host, motion, now, tracker, server)
        er = host.embodied
        await until(lambda: er.session.idle)
        er._finish_track('lost')
        decided[0] = False
        fresh_frame(host, now)
        er.on_live('user_text', utterance='new', user_utterance='gpt:2', at=now[0],
                   tool_routed=True, text='Find the same seal pup again.', status='complete')
        assert er.find_object("gpt:2", "seal pup", again=True)["accepted"]
        original = er._pending[0]
        assert er._search and er._search.live_utterance == 'gpt:2'
        await until(lambda: len(responses(server.wire)) == 2 and er.session.idle)
        cover_poses(host, now, 1.)
        er.segmenter.active = 'noise'
        er._utterance_event('onset', 'noise', now[0], now[0])
        er.tick()
        assert er._search and er._search.looking
        assert er._held and not er._newer_speech(original)
        er.on_live('user_text', utterance='next', user_utterance='gpt:3', at=now[0],
                   text='Stop', provisional=True)
        assert er._search is er._held is None and er._newer_speech(original)


async def test_old_room_noise_does_not_block_find_again_after_one_minute():
    now, server, tracker = [100.0], Server(responder()), FakeTracker()
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, find_again=True)) as (
            host, _a, motion, _c):
        await admitted(host, motion, now, tracker, server)
        er = host.embodied
        await until(lambda: er.session.idle)
        er._finish_track('revoked', hold=False)
        for offset, name in [(65., 'noise'), (1., 'fresh')]:
            start = now[0] - offset
            er._utterance_event('onset', name, start, start)
            er._utterance_event('end', name, start + .3, start + .3)
        er.tick()  # old end timestamp evicted while its onset remains in the ring
        assert f'{er._epoch}:noise' not in er._ended
        fresh_frame(host, now)
        say(host, 'Please find that same seal pup again.', live_id='e:0:u:2')
        assert er._live_map['e:0:u:2'] == (f'{er._epoch}:fresh', False)
        assert er._search and er._search.owner_request
        for name in ('one', 'two'):
            er._utterance_event('onset', name, now[0], now[0])
            er._utterance_event('end', name, now[0], now[0])
        say(host, 'Please find that same seal pup again.', live_id='e:0:u:3')
        assert er._live_map['e:0:u:3'][1]
        assert er._search is None


@pytest.mark.parametrize('words,claimed,status,echo,search', [
    ('Please find that same seal pup again.', False, 'complete', False, True),
    ('Please find it again.', False, 'complete', False, False),
    ('Please find that same book again.', False, 'complete', False, False),
    ('Can you find the laptop again?', False, 'complete', False, True),
    ('Loopy, yeah —can you try to find and look at the laptop screen', False, 'complete', False, True),
    ('Please find that same seal pup again.', False, 'complete', True, False),
    ('Please find that same seal pup again.', True, 'complete', False, False),
    ('Please find that same seal pup again.', False, 'disconnected', False, False),
])
async def test_named_gpt_search_after_split_audio_uses_fresh_frames_without_bearing(words, claimed, status, echo, search):
    now, server, tracker = [100.0], Server(responder()), FakeTracker()
    async with rig(clock=lambda: now[0], embodied=factory(
            server, now, tracker, find_again=True, transcript_source="gpt_live")) as (host, _a, motion, _c):
        await admitted(host, motion, now, tracker, server)
        er = host.embodied
        await until(lambda: er.session.idle)
        er._finish_track('revoked', hold=False)
        for i in (2, 1):
            er.segmenter.echo = echo and i == 2
            er._utterance_event('onset', f'u{i}', now[0]-i, now[0]-i)
            er._utterance_event('end', f'u{i}', now[0]-i+.4, now[0]-i+.4)
        fresh_frame(host, now)
        er.on_live('user_text', utterance='new', user_utterance='gpt:2', at=now[0],
                   body_claimed=claimed, text=words, status=status, provisional=False)
        assert er._live_map["gpt:2"][1] and er.fault is None
        assert bool(er._search) == search
        if search:
            assert er._search.owner_request
            assert er._pending[0].bearing is None


async def test_object_on_edge_of_frame_gets_a_reachable_target():
    now, server, tracker = [100.0], Server(responder()), FakeTracker()
    async with rig(clock=lambda: now[0], embodied=factory(server, now, tracker, find_again=True)) as (
            host, _a, motion, _c):
        er = host.embodied
        original = motion.body_policy
        try:
            motion.body_policy = SimpleNamespace()
            assert er._tracking_gaze(66, -6) == pytest.approx((50, -6))
            assert er._tracking_gaze(89, 0) is None
            assert er._tracking_gaze(-14, 4) == pytest.approx((-14, 4))
        finally:
            motion.body_policy = original


def test_embodied_object_gaze_has_priority_over_learned_face_follow():
    motion, permitted = track_face(10)
    motion.body_policy = SimpleNamespace(
        effect=None, can_follow_face=lambda now: False, request_owns_body=lambda: False,
        sample=lambda now, pose: pose,
    )
    effect = admit_track(motion, permitted)
    for _ in range(110):
        assert motion.update_track(effect, -14, -5, motion.now)
        follow(motion, 1, 10)
    assert motion.pose.yaw == pytest.approx(-14, abs=1.5)
    # A fresh target beyond the reach of a fixed torso must stay trackable.
    assert motion.gaze_reachable(46, 0)
    for _ in range(175):
        assert motion.update_track(effect, 46, 0, motion.now)
        follow(motion, 1, 10)
    assert motion.pose.yaw == pytest.approx(46, abs=1.5)
    assert motion.pose.body == pytest.approx(45, abs=1.5)
