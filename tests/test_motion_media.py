import asyncio
import math
import time
import urllib.error
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from loopy.devices.audio import FRAME_BYTES, OUTPUT_FRAMES, AudioBridge, PCMFrame
from loopy.devices.health import RobotHealth
from loopy.devices.media import (
    BufferedPlayback,
    configure_receive_audio,
    install_steady_clock,
    wait_speaker_stream,
)
from loopy.motion.expression import CLAMP, SLEW
from loopy.motion.motion import Face, Intent, Motion, Pose, antenna_step, head_error_deg


@pytest.mark.parametrize("field", ["right", "left"])
def test_play_antenna_reversal_brakes_over_several_ticks_with_full_range_and_speed(field):
    position = velocity = 0.
    history = []
    for goal in [75.] * 9 + [-110.] * 42 + [110.] * 57 + [0.] * 60:
        new = antenna_step(position, velocity, goal, .02, field)
        speed = (new - position) / .02
        assert abs(speed) <= SLEW[field] + 1e-6 and abs(new) <= CLAMP[field]
        assert abs(speed - velocity) <= 48.01
        history.append((new, speed))
        position, velocity = new, speed
    assert max(v for _, v in history) == pytest.approx(250.)
    assert history[50][0] == pytest.approx(-110., abs=.01)
    assert history[107][0] == pytest.approx(110., abs=.01)
    assert abs(position) < .01


def test_late_antenna_tick_does_not_catch_up_at_full_speed():
    assert antenna_step(20., 245., -100., .04, 'left') == pytest.approx(19.04)
    assert antenna_step(20., 245., 20., .04, 'right') == 20.


def test_reused_health_transport_resets_after_disconnect(monkeypatch):
    import http.client
    from unittest.mock import Mock

    import loopy.devices.health as reachy_health

    connection = Mock()
    response = Mock(status=200)
    response.read.return_value = b'{"alive": true}'
    connection.getresponse.side_effect = [http.client.RemoteDisconnected(), response]
    monkeypatch.setattr(
        reachy_health.http.client, "HTTPConnection", Mock(return_value=connection)
    )
    with RobotHealth("fake") as health:
        with pytest.raises(urllib.error.URLError):
            health.get("/api/daemon/status")
        connection.close.assert_called_once()
        assert health.get("/api/daemon/status") == {"alive": True}
    with pytest.raises(RuntimeError, match="closed"):
        health.get("/api/daemon/status")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, 31, True, "10"])
def test_reject_bad_tool_values(value):
    motion = Motion()
    with pytest.raises(ValueError):
        motion.submit("nod", value)
    assert motion.intents.empty()


def test_motion_limits_expiry_slew_and_coupling():
    motion = Motion()
    yaw_step = SLEW["yaw"] * 0.02 + 0.02
    for i in range(500):
        now = 100 + i * 0.02
        motion.face = Face(150 if i % 2 else -150, 90, now)
        previous = motion.pose
        pose = motion.step(now, 0.02)
        assert abs(pose.yaw) <= CLAMP["yaw"]
        assert abs(pose.pitch) <= CLAMP["pitch"]
        assert abs(pose.yaw - pose.body) <= 65
        assert abs(pose.yaw - previous.yaw) <= yaw_step
    motion.tracking = False
    motion.intents.put_nowait(Intent("look_left", 30, 0, 1))
    motion.step(200, 0.02)
    assert motion.active is None
    for i in range(200):
        motion.step(200 + i * 0.02, 0.02)
    assert abs(motion.pose.yaw) <= CLAMP["yaw"]


def test_startup_preserves_position_and_limits_transition():
    initial = Pose(pitch=31, roll=-18, x=-0.02, y=0.02, z=-0.02)
    motion = Motion(initial)
    pose = motion.step(100, 0.02)
    for field in initial.__dataclass_fields__:
        assert abs(getattr(pose, field) - getattr(initial, field)) <= SLEW[field] * .02 + 1e-9
    previous = pose
    pose = motion.step(101, 1)  # stalled tick must not jump
    for field in initial.__dataclass_fields__:
        assert abs(getattr(pose, field) - getattr(previous, field)) <= SLEW[field] * .04 + 1e-9
    assert pose.pitch < previous.pitch and pose.x > previous.x


def test_nod_is_visible_and_returns_to_rest_within_speed_limit():
    motion = Motion(track=False)
    motion.active = Intent("nod", 15, 100)
    pitches = []
    step = SLEW["pitch"] * 0.02 + 0.05
    for i in range(101):
        previous = motion.pose.pitch
        pose = motion.step(100 + i * 0.02, 0.02)
        assert abs(pose.pitch - previous) <= step
        pitches.append(pose.pitch)
    assert max(pitches) > min(pitches) + 3
    assert pitches[-1] < max(pitches) - 2


def test_stop_and_queue_bounds():
    motion = Motion()
    for _ in range(100):
        motion.submit("nod")
    assert motion.intents.qsize() == 8
    motion.submit("stop")
    assert motion.intents.qsize() == 1
    motion.step(time.monotonic(), 0.02)
    assert motion.paused and not motion.tracking
    assert motion.pose == Pose()
    assert "disabled" in Motion(enabled=False).submit("nod")


class Media:
    def get_input_audio_samplerate(self):
        return 16000

    def get_output_audio_samplerate(self):
        return 16000

    def push_audio_sample(self, sample):
        self.last = sample


@pytest.mark.asyncio
async def test_audio_bound_and_split_alignment():
    audio = AudioBridge(Media(), Motion())
    await audio.output(b"\x00\x00" * 100)
    assert audio.outgoing.empty()
    await audio.output(b"\x00\x00" * 380)
    assert len(audio.outgoing.get_nowait().pcm) == FRAME_BYTES
    frames = [bytes([i, 0]) * 480 for i in range(30)]
    producer = asyncio.create_task(audio.output(b"".join(frames)))
    await asyncio.sleep(0)
    assert audio.outgoing.qsize() == OUTPUT_FRAMES
    assert not producer.done()
    async with asyncio.timeout(1):
        received = [(await audio.outgoing.get()).pcm for _ in frames]
        await producer
    assert received == frames
    assert audio.dropped_out == 0
    with pytest.raises(ValueError):
        await audio.output(b"x")


@pytest.mark.asyncio
async def test_playback_resamples_and_cancels():
    media = Media()
    audio = AudioBridge(media, Motion())
    await audio.output(np.full(480 * 4, 1000, dtype="<i2").tobytes())
    task = asyncio.create_task(audio.playback())
    async with asyncio.timeout(0.5):
        while audio.played < 480 * 4:
            await asyncio.sleep(0.005)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert media.last.dtype == np.float32
    assert 0 < len(media.last) <= 640
    assert audio.played == 480 * 4


def test_express_resumes_after_stop():
    motion = Motion(track=False)
    motion.submit("stop")
    motion.step(1.0, 0.02)
    assert motion.paused
    motion.express("perk", 1.0)
    assert not motion.paused
    pose = motion.step(1.2, 0.02)
    assert pose.pitch < 0 or pose.right != 0


def test_completed_take_does_not_block_later_pose():
    from reachy_mini.motion.recorded_move import RecordedMove
    from reachy_mini.utils import create_head_pose

    from loopy.motion.moves import MoveSpec, MoveTake

    frames = []
    for pitch in (0.0, 10.0, 10.0):
        frames.append(
            {
                "head": create_head_pose(pitch=pitch, degrees=True).tolist(),
                "antennas": [0.0, 0.0],
                "body_yaw": 0.0,
            }
        )
    move = RecordedMove(
        {"description": "n", "time": [0.1, 0.2, 0.3], "set_target_data": frames}
    )
    spec = MoveSpec("emotions", "fake")
    motion = Motion(track=False)
    motion.take = MoveTake(move, spec, 1.0, 1.0, 0.0)
    for i in range(51):
        held = motion.step(i * .02, .02)
    assert motion.take is None
    assert abs(held.pitch) > 1
    motion.express("perk", 1.0)
    later = None
    for i in range(40):
        later = motion.step(1.02 + i * 0.02, 0.02)
    assert motion.expression.player.name == "perk"
    assert later.pitch < held.pitch


@pytest.mark.parametrize("ease", [0, .2, 1])
@pytest.mark.parametrize("expressiveness", [0, 1])
def test_center_releases_full_held_pose_and_stays_centered(ease, expressiveness):
    from loopy.motion.body import Pose
    from loopy.motion.expression import FIELDS, Offsets

    held = Pose(roll=8, pitch=6, yaw=18, body=12, x=.01)
    motion = Motion(initial=held, track=False, expressiveness=expressiveness)
    motion.expression.ease.value = ease
    motion.expression.hold_offsets(Offsets(*(getattr(held, f) for f in FIELDS)), 10)
    for i in range(100):
        motion.step(10 + i * .02, .02)
    assert motion.pose.yaw == pytest.approx(18)
    motion.submit("center")
    path = [motion.step(12 + i * .02, .02) for i in range(250)]
    for pose in path[-100:]:
        # Independent antenna expression remains allowed while the head centers.
        assert all(abs(getattr(pose, field)) < 1e-9
                   for field in ("roll", "pitch", "yaw", "body", "x", "y", "z"))
    assert motion.expression._look is None and not motion.tracking


@pytest.mark.parametrize("action", ["nod", "look_left"])
def test_requested_head_action_preempts_real_recorded_move(action):
    from reachy_mini.motion.recorded_move import RecordedMove
    from reachy_mini.utils import create_head_pose

    from loopy.motion.moves import MoveSpec, MoveTake

    # Settles at pitch 3, where a full 12 deg nod fits the shell envelope straight ahead.
    frames = [{"head": create_head_pose(pitch=p, degrees=True).tolist(),
               "antennas": [0, 0], "body_yaw": 0} for p in (0, 3, 3)]
    move = RecordedMove({"description": "long offline take", "time": [.1, .5, 10],
                         "set_target_data": frames})
    motion = Motion(track=False)
    motion.expression.ease.value = 1
    motion.take = MoveTake(move, MoveSpec("emotions", "fake"), 1, 1, 10)
    for i in range(50):
        motion.step(10 + i * .02, .02)
    origin = motion.pose
    assert motion.take is not None
    assert motion.submit(action, 12).startswith("Queued")
    path = [motion.step(11 + i * .02, .02) for i in range(200)]
    assert motion.take is None
    if action == "nod":
        assert max(p.pitch for p in path) - min(p.pitch for p in path) > 11.8
    else:
        assert max(p.yaw for p in path) >= 11.8
    assert path[-1].pitch == pytest.approx(origin.pitch)


@pytest.mark.parametrize("source", ["tool", "auto"])
def test_cancel_mid_nod_brakes_without_returning_to_old_origin(source):
    motion = Motion(track=False)
    motion.expression.ease.value = 1
    for i in range(150):
        motion.step(10 + i * .02, .02)
    motion.expression.beats.trigger("nod", 13, 12, source)
    for i in range(25):
        motion.step(13 + i * .02, .02)
    previous = motion.vel.pitch
    assert previous > 10
    origin = motion.pose.pitch
    motion.expression.env.note_voiced(13.5, 5)
    if source == "tool":
        motion.expression.release_channel("beat", 13.5)
    else:
        # Exercise an interruption discovered *inside* compose(), not only
        # direct channel revocation before the motor tick.
        motion.expression.force_state = "listening"
    path = []
    for i in range(100):
        path.append(motion.step(13.5 + i * .02, .02))
        assert -1e-9 <= motion.vel.pitch <= previous + 1e-9
        assert abs(motion.vel.pitch - previous) / .02 <= 60.001
        previous = motion.vel.pitch
    assert min(p.pitch for p in path) >= origin
    assert motion.vel.pitch == pytest.approx(0)
    assert motion.expression.beats.beat is None
    assert motion.expression.env.is_speaking(15)


@pytest.mark.parametrize("name", ["startle", "sulk", "command"])
def test_special_expression_eases_from_current_pose_without_adding_old_path(name):
    from loopy.motion.body import Pose
    from loopy.motion.expression import FIELDS, Offsets

    initial = Pose(roll=8, pitch=6, yaw=14, body=12)  # turned and tilted, but clear of the shell
    motion = Motion(initial=initial, track=False)
    motion.expression.ease.value = 1
    motion.expression.hold_offsets(Offsets(*(getattr(initial, f) for f in FIELDS)), 10)
    motion.step(10, .02)
    motion.express(name)
    first = motion.step(10, .02)
    assert first == initial  # The absolute special pose must not jump at entry.
    second = motion.step(10.02, .02)
    for field in ("roll", "pitch", "yaw", "body"):
        assert abs(getattr(second, field) - getattr(first, field)) < .15
    assert motion.expression.beats.beat is None and motion.expression._look is None


def test_latest_head_request_replaces_waiting_gesture_and_expired_request_is_dropped():
    from dataclasses import replace

    motion = Motion(track=False)
    motion.expression.ease.value = 1
    for i in range(150):
        motion.step(10 + i * .02, .02)
    motion.submit("nod", 12)
    for i in range(25):
        motion.step(13 + i * .02, .02)
    motion.submit("look_left", 12)
    motion.step(13.5, .02)
    motion.express("perk")  # Same handoff, latest expression replaces the look.
    for i in range(100):
        motion.step(13.52 + i * .02, .02)
        assert motion.expression._look is None
    assert motion.expression.player.name == "perk"
    assert motion.pose.pitch == pytest.approx(-12)
    motion.submit("nod", 12)
    for i in range(25):
        motion.step(15.52 + i * .02, .02)
    motion.submit("look_left", 12)
    motion.step(16.02, .02)
    motion._pending_head = replace(motion._pending_head, ttl=.01)
    for i in range(100):
        motion.step(16.04 + i * .02, .02)
        assert motion.expression._look is None
    assert motion._pending_head is None


def test_head_error_is_geodesic():
    pose = Pose(pitch=10)
    head = {"roll": 0.0, "pitch": math.radians(10), "yaw": 0.0}
    assert head_error_deg(pose, head) < 0.01
    head["pitch"] = math.radians(25)
    assert head_error_deg(pose, head) == pytest.approx(15, abs=0.2)


def test_startup_settles_before_face_tracking():
    motion = Motion()
    motion.settle_until = 103
    motion.face = Face(30, -20, 100)
    assert motion.step(100, 0.02) == Pose()
    motion.face = Face(30, -20, 104)
    for i in range(150):
        now = 104 + i * .02
        motion.face = Face(30, -20, now)
        pose = motion.step(now, .02)
        if i < 25:
            assert pose.yaw <= 4  # Initial pose owns the head before tracking.
    assert pose.yaw == pytest.approx(30)


@pytest.mark.asyncio
async def test_playback_hands_complete_stream_to_sdk_without_second_pacer():
    audio = AudioBridge(Media(), Motion())
    audio.outgoing = SimpleNamespace(
        get=AsyncMock(
            side_effect=[PCMFrame(bytes(FRAME_BYTES), 0)] * 50 + [asyncio.CancelledError()]
        )
    )
    chunks = []
    audio.media.push_audio_sample = chunks.append
    with pytest.raises(asyncio.CancelledError):
        async with asyncio.timeout(0.1):
            await audio.playback()
    assert audio.played == 24000
    # The resampler retains a small filter tail; it must preserve the stream.
    assert 15500 < sum(len(chunk) for chunk in chunks) <= 16000


def test_media_clock_preserves_origin_and_advances_with_raw_time(monkeypatch):
    pytest.importorskip("gi")
    raw = [5_000_000_000]
    monkeypatch.setattr("loopy.devices.media.time.clock_gettime_ns", lambda _: raw[0])
    pipeline = SimpleNamespace(
        get_clock=lambda: SimpleNamespace(get_time=lambda: 20_000_000_000),
        use_clock=lambda clock: setattr(pipeline, "selected", clock),
        set_clock=lambda clock: True,
    )
    clock = install_steady_clock(pipeline)
    assert pipeline.selected is clock
    assert clock.get_time() == 20_000_000_000
    raw[0] += 3_000_000_000
    assert clock.get_time() == 23_000_000_000


def test_playback_timestamps_absorb_jitter_and_recover_after_long_gap():
    pytest.importorskip("gi")
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)
    now = [1_000_000_000]
    buffers = []
    appsrc = SimpleNamespace(
        get_current_running_time=lambda: now[0],
        emit=lambda _, buf: buffers.append(buf) or Gst.FlowReturn.OK,
    )
    media = Media()
    media.audio = SimpleNamespace(_appsrc=appsrc)
    media.get_output_channels = lambda: 2
    playback = BufferedPlayback(media, lead_ms=150)
    # 100 ms packets with a 50 ms delay in the second arrival.
    chunk = np.full(1600, 0.2, dtype=np.float32)
    first_lead = playback.push(chunk)
    now[0] += 150_000_000
    playback.push(chunk)
    now[0] += 50_000_000
    playback.push(chunk)
    assert first_lead == pytest.approx(0.15)
    assert [b.pts for b in buffers] == [1_150_000_000, 1_250_000_000, 1_350_000_000]
    assert all(b.duration == 100_000_000 for b in buffers)
    assert all(b.get_size() == 1600 * 2 * 4 for b in buffers)
    assert playback.rebuffers == 0
    assert playback.stats()["playback_min_lead_ms"] == 100
    assert buffers[0].has_flags(Gst.BufferFlags.DISCONT)
    assert not buffers[1].has_flags(Gst.BufferFlags.DISCONT)
    # If the reserve is exhausted, restart ahead of the mixer instead of
    # submitting stale samples that it can silently discard, and further
    # ahead than before.
    now[0] = 1_600_000_000
    playback.push(chunk)
    assert buffers[-1].pts == 1_950_000_000
    assert buffers[-1].has_flags(Gst.BufferFlags.DISCONT)
    assert playback.rebuffers == 1
    assert playback.stats()["playback_max_late_ms"] == 150
    # The production reserve must absorb the 370 ms packet interval measured
    # in a live session without cutting an already playing utterance.
    now[0] = 2_000_000_000
    production = BufferedPlayback(media)
    production.push(chunk)
    previous_end = buffers[-1].pts + buffers[-1].duration
    now[0] += 370_000_000
    production.push(chunk)
    assert production.rebuffers == 0
    assert buffers[-1].pts == previous_end


def test_playback_rejects_missing_clock_and_failed_push():
    pytest.importorskip("gi")
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)
    media = Media()
    media.get_output_channels = lambda: 2
    media.audio = SimpleNamespace(
        _appsrc=SimpleNamespace(
            get_current_running_time=lambda: Gst.CLOCK_TIME_NONE,
            emit=lambda *_: Gst.FlowReturn.FLUSHING,
        )
    )
    playback = BufferedPlayback(media)
    chunk = np.zeros(320, dtype=np.float32)
    with pytest.raises(RuntimeError, match="clock"):
        playback.push(chunk)
    media.audio._appsrc.get_current_running_time = lambda: 0
    with pytest.raises(RuntimeError, match="rejected audio"):
        playback.push(chunk)


def test_quiet_stream_replenishes_reserve_before_delayed_speech():
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)
    now, buffers = [0], []
    appsrc = SimpleNamespace(
        get_current_running_time=lambda: now[0],
        emit=lambda _, buffer: buffers.append(buffer) or Gst.FlowReturn.OK,
    )
    media = SimpleNamespace(
        audio=SimpleNamespace(_appsrc=appsrc),
        get_output_audio_samplerate=lambda: 16000,
        get_output_channels=lambda: 2,
    )
    playback = BufferedPlayback(media)
    for i in range(20):
        now[0] = i * 110_000_000
        playback.push(np.zeros(1600, dtype=np.float32))
    # Without refill, the first speech chunk would have only 200 ms lead.
    # The following observed 344 ms packet interval would interrupt speech.
    now[0] = 2_200_000_000
    playback.push(np.full(1600, 0.1, dtype=np.float32))
    now[0] += 344_000_000
    playback.push(np.full(1600, 0.1, dtype=np.float32))
    assert playback.rebuffers == 0
    assert playback.silence_refills > 0
    assert buffers[-1].pts - now[0] > 100_000_000
    # No samples removed, and timestamps never run backwards/overlap.
    assert len(buffers) == 22
    assert all(
        b.pts >= a.pts + a.duration for a, b in zip(buffers, buffers[1:], strict=False)
    )


def test_playback_rejects_burst_beyond_bounded_scheduling_horizon():
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)
    accepted = []
    appsrc = SimpleNamespace(
        get_current_running_time=lambda: 0,
        emit=lambda _, buffer: accepted.append(buffer) or Gst.FlowReturn.OK,
    )
    media = SimpleNamespace(
        audio=SimpleNamespace(_appsrc=appsrc),
        get_output_audio_samplerate=lambda: 16000,
        get_output_channels=lambda: 2,
    )
    playback = BufferedPlayback(media)
    chunk = np.full(1600, 0.1, dtype=np.float32)
    for _ in range(21):
        playback.push(chunk)
    before = vars(playback).copy()
    with pytest.raises(RuntimeError, match="scheduling budget"):
        playback.push(chunk)
    assert vars(playback) == before
    assert len(accepted) == 21
    assert playback.stats()["playback_max_lead_ms"] == 2500
    appsrc.get_property = lambda _: 750_000_000
    with pytest.raises(RuntimeError, match="queue must exceed"):
        BufferedPlayback(media)


@pytest.fixture
def capacity_media():
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)
    now, buffers = [0], []
    media = SimpleNamespace(
        audio=SimpleNamespace(_appsrc=SimpleNamespace(
            get_current_running_time=lambda: now[0],
            emit=lambda _, buffer: buffers.append(buffer) or Gst.FlowReturn.OK,
        )),
        get_input_audio_samplerate=lambda: 24000,
        get_output_audio_samplerate=lambda: 16000,
        get_output_channels=lambda: 2,
    )
    return media, now, buffers


@pytest.mark.asyncio
async def test_capacity_wait_preserves_quiet_buffer_and_timeline(capacity_media, monkeypatch):
    media, now, buffers = capacity_media
    playback = BufferedPlayback(media, lead_ms=1600)
    quiet = np.zeros(1600, dtype=np.float32)
    for _ in range(9):
        playback.push(quiet)
    before_pts, before_silence = playback.next_pts, playback.silence_ns
    real_sleep = asyncio.sleep

    async def advance(seconds):
        assert playback.next_pts == before_pts
        assert playback.silence_ns == before_silence
        now[0] += round(seconds * 1e9)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", advance)
    lead = await playback.push_when_ready(quiet)
    assert lead == pytest.approx(2.4)
    assert playback.silence_ns == 1_000_000_000
    assert playback.silence_refills == playback.rebuffers == 0
    assert len(buffers) == 10
    assert buffers[-1].pts == before_pts
    assert playback.stats()["playback_capacity_waits"] == 1
    assert playback.stats()["playback_max_lead_ms"] == 2500
    assert playback.stats()["playback_blocked_buffer_ms"] == 100


@pytest.mark.asyncio
async def test_capacity_wait_stalled_clock_and_cancellation(capacity_media):
    media, now, buffers = capacity_media
    playback = BufferedPlayback(media, lead_ms=1600)
    chunk = np.full(1600, 0.1, dtype=np.float32)
    for _ in range(9):
        playback.push(chunk)
    with pytest.raises(RuntimeError, match=r"did not recover.*lead=2500.*buffer=100"):
        await playback.push_when_ready(chunk, timeout=0.02)
    task = asyncio.create_task(playback.push_when_ready(chunk))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(buffers) == 9
    assert playback.next_pts == 2_500_000_000
    assert playback.rebuffers == 0
    now[0] = 100_000_000
    await playback.push_when_ready(chunk)
    assert len(buffers) == 10


@pytest.mark.asyncio
async def test_capacity_retry_rechecks_lease_before_sdk_admission(capacity_media, monkeypatch):
    from loopy.devices.media import PlaybackRevoked

    media, now, buffers = capacity_media
    playback = BufferedPlayback(media, lead_ms=1600)
    chunk = np.full(1600, .1, dtype=np.float32)
    for _ in range(9):
        playback.push(chunk)
    valid = [True]
    real_sleep = asyncio.sleep

    async def revoke_and_free_capacity(_seconds):
        now[0] = 100_000_000
        valid[0] = False
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", revoke_and_free_capacity)
    with pytest.raises(PlaybackRevoked):
        await playback.push_when_ready(chunk, valid=lambda: valid[0])
    assert len(buffers) == 9
    assert playback.next_pts == 2_500_000_000


@pytest.mark.asyncio
async def test_hq_playback_burst_preserves_samples_and_expression_timing(capacity_media, monkeypatch):
    media, now, buffers = capacity_media
    heard = []
    motion = SimpleNamespace(expression=SimpleNamespace(
        hear_playback=lambda pcm, at: heard.append((pcm.copy(), at))
    ))
    audio = AudioBridge(media, motion, playback_lead_ms=1600)
    own_speech = []
    audio.speech_listener = lambda pcm, at: own_speech.append((pcm.copy(), at))
    marked = []
    audio.utterance = "sim-utterance"
    audio.marked_chunk_listener = lambda key, at, n: marked.append((key, at, n))
    real_sleep = asyncio.sleep

    async def advance(seconds):
        now[0] += round(seconds * 1e9)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", advance)
    monkeypatch.setattr("loopy.devices.audio.time", SimpleNamespace(monotonic=lambda: now[0] / 1e9))
    # One packet larger than the Python queue, passed through the real HQ
    # resampler. Different frame values expose duplication, loss and reordering.
    frames = [np.full(480, 1000 + i, dtype="<i2") for i in range(150)]
    player = asyncio.create_task(audio.playback())
    try:
        async with asyncio.timeout(2):
            await audio.output(b"".join(frame.tobytes() for frame in frames))
            while audio.played < 480 * len(frames):
                await real_sleep(0)
        assert audio.dropped_out == 0
        assert audio.playback_buffer.capacity_waits > 0
        assert audio.playback_buffer.max_scheduled_ahead_ns <= 2_500_000_000
        assert len(heard) + len(audio._play_pending) == len(frames)
        assert audio.pending_speech_frames == len(audio._play_pending)
        assert marked == [("sim-utterance", at, len(pcm)) for pcm, at in own_speech]
        np.testing.assert_array_equal(
            np.concatenate([pcm for pcm, _ in heard]),
            np.concatenate(frames[:len(heard)]).astype(np.float32) / 32768,
        )
        assert [stamp for _, stamp in own_speech] == [stamp for _, stamp in heard]
        np.testing.assert_array_equal(np.stack([pcm for pcm, _ in own_speech]), np.stack(frames[:len(heard)]) / np.float32(32768))
        assert heard[0][1] == pytest.approx(1.6)
        assert all(b > a for (_, a), (_, b) in zip(heard, heard[1:], strict=False))
        assert all(b.pts == a.pts + a.duration
                   for a, b in zip(buffers, buffers[1:], strict=False))
        # soxr retains a short tail; emitted audio remains ordered and complete.
        actual = np.concatenate([
            np.frombuffer(b.extract_dup(0, b.get_size()), dtype=np.float32).reshape(-1, 2)[:, 0]
            for b in buffers
        ])
        import soxr

        expected = soxr.ResampleStream(24000, 16000, 1, quality="HQ").resample_chunk(
            np.concatenate(frames).astype(np.float32) / 32768
        )
        np.testing.assert_array_equal(actual, expected)
    finally:
        player.cancel()
        await asyncio.gather(player, return_exceptions=True)


@pytest.mark.asyncio
async def test_five_minutes_quiet_then_catchup_at_accepted_reserve(capacity_media, monkeypatch):
    media, now, buffers = capacity_media
    playback = BufferedPlayback(media, lead_ms=1600)
    quiet = np.zeros(320, dtype=np.float32)
    real_sleep = asyncio.sleep

    async def advance(seconds):
        now[0] += round(seconds * 1e9)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", advance)
    for _ in range(15000):
        await playback.push_when_ready(quiet)
        now[0] += 20_100_000
    assert playback.silence_refills > 0
    speech = np.full(320, 0.1, dtype=np.float32)
    now[0] += 850_000_000
    for _ in range(100):
        await playback.push_when_ready(speech)
    assert len(buffers) == 15100
    assert playback.rebuffers == playback.speech_rebuffers == 0
    assert playback.capacity_waits > 0
    assert playback.max_scheduled_ahead_ns <= 2_500_000_000
    assert all(b.pts >= a.pts + a.duration
               for a, b in zip(buffers, buffers[1:], strict=False))


def test_a_small_reserve_grows_after_a_gap_in_a_word_and_not_after_a_pause(capacity_media):
    media, now, _ = capacity_media
    playback, word, pause = BufferedPlayback(media, lead_ms=400), np.full(320, .1, np.float32), np.zeros(320, np.float32)

    def say(piece, late_ms=20):
        now[0] += late_ms * 1_000_000
        return playback.push(piece)

    assert [say(word) for _ in range(3)] == pytest.approx([.4] * 3)
    say(pause)
    assert say(word, 3000) == pytest.approx(.4)  # the next thing it says
    assert say(word, 500) == pytest.approx(.6)  # this was a gap
    assert say(word, 700) == say(word, 900) == pytest.approx(.8)  # never more than that
    assert playback.stats()["playback_reserve_ms"] == 800 and playback.stats()["speech_rebuffers"] == 3
    say(pause, 1000)
    assert playback.push(pause, .1) == pytest.approx(.82)  # a sound of the app's own changes nothing about it
    assert playback.stats()["playback_reserve_ms"] == 800
    own = BufferedPlayback(media, lead_ms=400)
    for late_ms in (20, 500):
        now[0] += late_ms * 1_000_000
        assert own.push(word, .1) == pytest.approx(.1) and own.stats()["playback_reserve_ms"] == 400  # nor does a gap in such a sound
    patient = BufferedPlayback(media, lead_ms=1200)
    for late_ms in (20, 1500):
        now[0] += late_ms * 1_000_000
        assert patient.push(word) == pytest.approx(1.2)


@pytest.mark.asyncio
async def test_mac_receive_pipeline_keeps_native_clock_and_exposes_decoder(monkeypatch):
    from loopy.devices import devices, media

    decoder = object()
    monkeypatch.setattr(devices, 'sys', SimpleNamespace(platform='darwin'))
    monkeypatch.setattr(media, 'install_steady_clock', lambda _: pytest.fail("unexpected clock change"))
    monkeypatch.setattr(media, 'wait_speaker_stream', AsyncMock())
    monkeypatch.setattr(media, 'configure_receive_audio', lambda _: decoder)
    pipeline = SimpleNamespace(get_by_name=lambda _: None)
    audio = SimpleNamespace(_pipeline_record=pipeline, _audio_send_ready=True,
                            _appsrc=SimpleNamespace(set_property=lambda *_: None))
    devices_in_use = SimpleNamespace(audio=audio, get_audio_sample=lambda: np.zeros(320))
    assert await devices.prepare_media(devices_in_use) is decoder
    audio._pipeline_record = None
    with pytest.raises(RuntimeError, match="pipeline"):
        await devices.prepare_media(devices_in_use)


def test_receive_audio_configures_real_gstreamer_jitter_and_decoder():
    pytest.importorskip("gi")
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)
    pipeline = Gst.Pipeline.new("receive-test")
    jitter = Gst.ElementFactory.make("rtpjitterbuffer")
    decoder = Gst.ElementFactory.make("opusdec")
    if jitter is None or decoder is None:
        pytest.skip("GStreamer RTP/Opus plugins are not installed")
    pipeline.add(jitter)
    pipeline.add(decoder)
    jitter.set_property("latency", 10)
    properties = {}
    audio = SimpleNamespace(
        _pipeline_record=pipeline,
        _webrtcbin=SimpleNamespace(set_property=properties.__setitem__),
    )
    assert configure_receive_audio(audio) is decoder
    assert properties["latency"] == 200
    assert jitter.get_property("latency") == 200
    if jitter.find_property("max-ts-offset-adjustment"):
        assert jitter.get_property("max-ts-offset-adjustment") == 2 * Gst.MSECOND
    assert decoder.get_property("plc")
    assert decoder.get_property("use-inband-fec")
    bridge = AudioBridge(Media(), Motion())
    bridge.mic_decoder = decoder
    status = bridge.stats()
    assert status['mic_opus']['num-gap'] == status['mic_opus']['plc-num-samples'] == 0
    assert status['mic_discontinuities'] == 0


@pytest.mark.asyncio
async def test_speaker_readiness_requires_paced_real_rtp():
    pytest.importorskip("gi")
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)
    elements = ("audiotestsrc", "audioconvert", "opusenc", "rtpopuspay", "fakesink")
    if missing := [name for name in elements if Gst.ElementFactory.find(name) is None]:
        pytest.skip(f"GStreamer is missing {', '.join(missing)}")
    pipeline = Gst.parse_launch(
        "audiotestsrc is-live=true wave=silence samplesperbuffer=160 ! "
        "audio/x-raw,rate=16000,channels=2 ! audioconvert ! "
        "opusenc name=send_opusenc frame-size=10 ! "
        "rtpopuspay name=send_rtppay ! fakesink sync=false async=false"
    )
    try:
        pipeline.set_state(Gst.State.PLAYING)
        rate = await wait_speaker_stream(
            SimpleNamespace(_pipeline_record=pipeline), sample_period=0.3, timeout=3
        )
        assert 70 <= rate <= 130
    finally:
        pipeline.set_state(Gst.State.NULL)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_speaker_readiness_stall_and_cancellation_remove_probe(cancel):
    removed = []
    pad = SimpleNamespace(add_probe=lambda *_: 123, remove_probe=removed.append)
    pay = SimpleNamespace(get_static_pad=lambda _: pad)
    encoder = SimpleNamespace(get_property=lambda _: 10)
    audio = SimpleNamespace(
        _pipeline_record=SimpleNamespace(
            get_by_name=lambda name: pay if name == "send_rtppay" else encoder
        )
    )
    task = asyncio.create_task(
        wait_speaker_stream(audio, timeout=0.06, sample_period=0.01)
    )
    if cancel:
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(RuntimeError, match="did not become steady"):
            await task
    assert removed == [123]


@pytest.mark.asyncio
async def test_speaker_readiness_rejects_full_second_packet_bursts():
    callbacks, removed = [], []
    pad = SimpleNamespace(
        add_probe=lambda _, callback: callbacks.append(callback) or 123,
        remove_probe=removed.append,
    )
    pay = SimpleNamespace(get_static_pad=lambda _: pad)
    encoder = SimpleNamespace(get_property=lambda _: 10)
    audio = SimpleNamespace(
        _pipeline_record=SimpleNamespace(
            get_by_name=lambda name: pay if name == "send_rtppay" else encoder
        )
    )

    async def burst():
        await asyncio.sleep(0.02)
        while True:
            for _ in range(100):
                callbacks[0](None, None)
            await asyncio.sleep(1)

    producer = asyncio.create_task(burst())
    try:
        with pytest.raises(RuntimeError, match="did not become steady"):
            await wait_speaker_stream(audio, timeout=2.15)
    finally:
        producer.cancel()
        await asyncio.gather(producer, return_exceptions=True)
    assert removed == [123]


