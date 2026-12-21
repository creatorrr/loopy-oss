"""Device boundary tests with synthetic media, HTTP and temporary git repos."""
from __future__ import annotations

import asyncio
import fcntl
import subprocess
import sys
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

import loopy.devices.devices as devices
from loopy.contracts.observations import ObservationHub


class AppSrc:
    def __init__(self, results=(True, True)):
        self.results = iter(results)
        self.events = []

    def send_event(self, event):
        self.events.append(event)
        return next(self.results)


class Pipeline:
    def __init__(self, result='success'):
        self.result = result
        self.states = []

    def set_state(self, state):
        self.states.append(state)
        return self.result

    def get_state(self, timeout):
        return self.result, self.states[-1] if self.states else "playing", None


@pytest.fixture
def gst(monkeypatch):
    value = SimpleNamespace(
        SECOND=1_000_000_000,
        Event=SimpleNamespace(new_flush_start=lambda: 'start',
                              new_flush_stop=lambda reset_time: ('stop', reset_time)),
        State=SimpleNamespace(PAUSED='paused', PLAYING='playing'),
        StateChangeReturn=SimpleNamespace(FAILURE='failure', SUCCESS='success', ASYNC='async', NO_PREROLL='no_preroll'),
    )
    monkeypatch.setitem(sys.modules, 'gi.repository', SimpleNamespace(Gst=value))
    return value


class Connection:
    def __init__(self, *, status=204, error=None):
        self.status, self.error = status, error
        self.requests = []
        self.closed = False
        self.read_limit = None

    def request(self, *args, **kwargs):
        self.requests.append((args, kwargs))
        if self.error:
            raise self.error

    def getresponse(self):
        return self

    def read(self, limit):
        self.read_limit = limit
        return b''

    def close(self):
        self.closed = True


def audio(*, results=(True, True), state_result='success'):
    return SimpleNamespace(_appsrc=AppSrc(results), _appsrc_pts=123,
                           _pipeline=Pipeline(state_result), _head_wobbler=None,
                           clear_player=lambda: None)


def network_clear(device, connection):
    seen = []
    def factory(host, port, timeout):
        seen.append((host, port, timeout))
        return connection
    return devices.VerifiedPlayerClear(device, 'robot.invalid', timeout=.7,
                                       connection_factory=factory), seen


@pytest.mark.parametrize('status', [200, 204, 299])
def test_remote_clear_requires_http_success_and_flushes_only_send_branch(gst, status):
    device, connection = audio(), Connection(status=status)
    clear, opened = network_clear(device, connection)
    clear()
    assert clear.confirmed
    assert opened == [('robot.invalid', 8000, .7)]
    assert device._appsrc.events == ['start', ('stop', False)]
    assert device._pipeline.states == []  # Recording/camera pipeline stays running.
    assert device._appsrc_pts == -1
    assert connection.requests == [(('POST', '/api/media/clear_incoming_audio'), {'body': b''})]
    assert connection.read_limit == 4096
    assert connection.closed


@pytest.mark.parametrize('status', [199, 300, 404, 500])
def test_non_2xx_remote_clear_never_reports_confirmation(gst, status):
    clear, _ = network_clear(audio(), Connection(status=status))
    clear.confirmed = True
    with pytest.raises(RuntimeError, match='acknowledged'):
        clear()
    assert not clear.confirmed


@pytest.mark.parametrize('error', [TimeoutError(), OSError('connection unavailable')])
def test_remote_clear_timeout_or_network_failure_propagates_and_closes(gst, error):
    connection = Connection(error=error)
    clear, _ = network_clear(audio(), connection)
    clear.confirmed = True
    with pytest.raises(type(error)):
        clear()
    assert not clear.confirmed
    assert connection.closed


def test_send_branch_refusal_cannot_claim_remote_clear(gst):
    connection = Connection()
    clear, opened = network_clear(audio(results=(True, False)), connection)
    with pytest.raises(RuntimeError, match='flush'):
        clear()
    assert not clear.confirmed
    assert opened == []


def test_local_clear_checks_flush_and_pipeline_instead_of_swallowing_sdk_failure(gst):
    device = audio()
    def swallowed_sdk():
        raise AssertionError('Do not trust the SDK no-op clear path')
    device.clear_player = swallowed_sdk
    clear = devices.VerifiedPlayerClear(device, 'localhost', local=True)
    clear()
    assert clear.confirmed
    assert device._appsrc.events == ['start', ('stop', False)]
    assert device._pipeline.states == []


@pytest.mark.parametrize('failure', ['missing_appsrc', 'flush_refused', 'state_failed'])
def test_local_clear_failure_never_reports_confirmation(gst, failure):
    device = audio(results=(True, False) if failure == 'flush_refused' else (True, True),
                   state_result='failure' if failure == 'state_failed' else 'success')
    if failure == 'missing_appsrc':
        device._appsrc = None
    clear = devices.VerifiedPlayerClear(device, 'localhost', local=True)
    clear.confirmed = True
    with pytest.raises(RuntimeError):
        clear()
    assert not clear.confirmed


def git(root, *args):
    return subprocess.run(['git', '-c', 'user.name=Offline Test', '-c', 'user.email=offline@example.invalid',
                           '-c', 'commit.gpgsign=false', '-c', 'core.hooksPath=/dev/null', *args],
                          cwd=root, check=True, text=True, capture_output=True).stdout.strip()


def test_git_worktrees_resolve_the_original_legacy_lock(tmp_path):
    root = tmp_path / 'main'
    root.mkdir()
    git(root, 'init', '-q')
    git(root, 'commit', '--allow-empty', '-qm', 'fixture')
    worktree = tmp_path / 'parallel'
    git(root, 'worktree', 'add', '--detach', str(worktree))
    original = devices.owner_lock_path(root, 'same-hardware')
    parallel = devices.owner_lock_path(worktree, 'same-hardware')
    assert original == parallel == root / '.reachy-app.lock'
    with original.open('a') as legacy:
        fcntl.flock(legacy, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match='owns'):
            with devices.robot_owner(parallel):
                pass
    with devices.robot_owner(parallel):
        with pytest.raises(RuntimeError, match='owns'):
            with devices.robot_owner(original):
                pass
    with devices.robot_owner(original):
        pass


def test_owner_lock_refuses_symlinks_without_touching_target(tmp_path):
    target = tmp_path / 'target'
    target.write_text('preserved')
    lock = tmp_path / 'owner'
    lock.symlink_to(target)
    with pytest.raises(OSError):
        with devices.robot_owner(lock):
            pass
    assert target.read_text() == 'preserved'


@dataclass(frozen=True)
class Pose:
    x: float = 0.
    pitch: float = 12.


async def until(predicate, timeout=1):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(.001)


@pytest.mark.parametrize("detailed, size, expected", [
    (False, (720, 1280), (720, 1280)),
    (True, (720, 1280), (720, 1280)),
    (True, (1080, 1920), (1080, 1920)),
    (False, (1080, 1920), (720, 1280)),
])
async def test_cloud_capture_preserves_wireless_native_resolution(detailed, size, expected):
    import cv2

    from loopy.motion.motion import Motion
    image = np.full((*size, 3), 70, np.uint8)
    class Media:
        def get_frame(self):
            return image
    hub = ObservationHub()
    task = asyncio.create_task(devices.camera_capture(Media(), hub, Motion(track=False), fps=15,
                                                       high_detail=lambda: detailed))
    try:
        await until(lambda: hub.latest_video is not None)
        result = cv2.imdecode(np.frombuffer(hub.latest_video.jpeg,np.uint8),1)
        assert result.shape == (*expected, 3)
        assert hub.latest_video.source_size == size[::-1]
        assert not image.flags.writeable
    finally:
        task.cancel()
        await asyncio.gather(task,return_exceptions=True)


@pytest.mark.parametrize("video_enabled", [True, False])
async def test_shared_capture_feeds_real_attention_without_a_second_reader(monkeypatch, video_enabled):
    from loopy.motion.motion import FaceTracker, Motion

    frames, detected, encoded, projections = [], [], [], []
    class Media:
        def get_frame(self):
            frame = np.full((24, 32, 3), len(frames), dtype=np.uint8)
            frames.append(frame)
            return frame
    class Detector:
        SIZE = (32, 24)
        closed = False
        async def start(self):
            pass
        async def detect(self, frame, received_at):
            detected.append(frame)
            return [(8, 6, 16, 12, .95)]
        async def close(self):
            self.closed = True
    def project(u, v, *, perform_movement):
        assert not perform_movement
        projections.append((u, v))
        return np.eye(4)
    def encode(_suffix, frame, _options):
        encoded.append(frame)
        return True, np.frombuffer(b'jpeg', dtype=np.uint8)
    cv2 = SimpleNamespace(resize=lambda value, shape: value, imencode=encode, IMWRITE_JPEG_QUALITY=1)
    monkeypatch.setitem(sys.modules, 'cv2', cv2)
    tracker, motion, hub = FaceTracker(), Motion(track=True), ObservationHub()
    tracker.detector = Detector()
    mini = SimpleNamespace(look_at_image=project)
    capture = asyncio.create_task(devices.camera_capture(
        Media(), hub, motion, attention=tracker, fps=15, video_enabled=video_enabled, video_format="jpeg"))
    consumer = asyncio.create_task(tracker.run_offered(mini, motion))
    try:
        await until(lambda: tracker.detections >= 3)
        assert tracker.available and motion.observation.candidates
        assert all(any(frame is source for source in frames) for frame in detected)
        assert all(not frame.flags.writeable for frame in detected)
        # This detector supplies boxes without eye landmarks.
        assert projections[0] == pytest.approx((16, 6 + 12 * .40))
        assert bool(encoded) == video_enabled
        assert bool(hub.video_snapshot()) == video_enabled
    finally:
        capture.cancel()
        consumer.cancel()
        await asyncio.gather(capture, consumer, return_exceptions=True)
    assert tracker.detector.closed
    assert motion.observation is None


async def test_camera_retains_receipt_time_through_encoding_and_marks_commanded_pose(monkeypatch):
    now = [10.]
    hub = ObservationHub(clock=lambda: now[0])
    frame = np.zeros((4, 6, 3), dtype=np.uint8)
    calls = []
    class Media:
        def get_frame(self):
            return frame if not calls else None
    class Attention:
        def offer_frame(self, value, **metadata):
            calls.append((value, metadata))
    def encode(*args):
        now[0] = 12.  # Delayed JPEG completion must not upgrade frame freshness.
        return True, np.frombuffer(b'encoded', dtype=np.uint8)
    cv2 = SimpleNamespace(resize=lambda value, shape: value, imencode=encode, IMWRITE_JPEG_QUALITY=1)
    monkeypatch.setitem(sys.modules, 'cv2', cv2)
    monkeypatch.setattr(devices, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    async def offloop(fn, *args, **kwargs):
        return fn(*args, **kwargs)
    monkeypatch.setattr(devices.asyncio, 'to_thread', offloop)
    task = asyncio.create_task(devices.camera_capture(Media(), hub, SimpleNamespace(pose=Pose()), attention=Attention(), video_format="jpeg"))
    try:
        await until(lambda: hub.latest_video is not None)
        observed = hub.latest_video
        assert observed.captured_at == 10.
        assert observed.received_at == 12.
        assert observed.capture_provenance == 'receipt_estimate'
        assert observed.pose.provenance == 'commanded_target'
        assert observed.pose.sampled_at == 10.
        assert not observed.pose_at_exposure
        assert hub.video_snapshot(max_age=1) is None
        assert calls[0][1] == {'received_at': 10., 'sequence': 1}
        assert not calls[0][0].flags.writeable
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_empty_camera_polls_withdraw_stale_vision_and_recover_on_same_reader(monkeypatch):
    now = [10.]
    hub = ObservationHub(clock=lambda: now[0])
    hub.publish_video(b'prior')
    requests = []
    yielded = False

    class Media:
        def get_frame(self):
            nonlocal yielded
            if yielded:
                return None
            if len(requests) == 2:
                yielded = True
                return np.zeros((4, 6, 3), dtype=np.uint8)
            now[0] += 1
            return None

    async def offloop(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    media = Media()
    monkeypatch.setattr(devices.asyncio, 'to_thread', offloop)
    monkeypatch.setattr(devices, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(devices, '_request_camera_keyframe',
                        lambda owner, n: requests.append((owner, n, now[0], hub.camera_fault, hub.latest_video)))
    camera = asyncio.create_task(devices.camera_capture(
        media, hub, SimpleNamespace(pose=Pose()), fps=500, video_format='raw'))
    try:
        await until(lambda: yielded and hub.camera_fault is None and hub.latest_video is not None)
        assert requests == [(media, 1, 13., 'camera_no_frames', None),
                            (media, 2, 18., 'camera_no_frames', None)]
        assert hub.latest_video.captured_at == 18.
    finally:
        camera.cancel()
        await asyncio.gather(camera, return_exceptions=True)


async def test_camera_failure_withdraws_vision_without_killing_voice_owner(monkeypatch):
    hub = ObservationHub()
    hub.publish_video(b'prior')
    calls = []
    class Media:
        def get_frame(self):
            calls.append(True)
            raise OSError('camera unavailable')
    async def offloop(fn, *args, **kwargs):
        return fn(*args, **kwargs)
    monkeypatch.setattr(devices.asyncio, 'to_thread', offloop)
    voice = asyncio.create_task(asyncio.Event().wait())
    camera = asyncio.create_task(devices.camera_capture(Media(), hub, SimpleNamespace(pose=Pose())))
    try:
        await until(lambda: hub.camera_fault is not None)
        assert hub.video_snapshot() is None
        assert not camera.done()
        assert not voice.done()
        assert len(calls) == 1
    finally:
        camera.cancel()
        voice.cancel()
        await asyncio.gather(camera, voice, return_exceptions=True)


async def test_camera_timeout_retains_one_reader_and_shutdown_joins_it(monkeypatch):
    hub = ObservationHub()
    hub.publish_video(b'prior')
    gate = asyncio.Event()
    calls = []
    class Media:
        def get_frame(self):
            raise AssertionError('Off-loop wrapper should block this synthetic read')
    async def offloop(fn, *args, **kwargs):
        calls.append(fn)
        await gate.wait()
        return None
    original_wait = asyncio.wait
    async def brief_wait(fs, *, timeout):
        return await original_wait(fs, timeout=min(timeout, .01))
    monkeypatch.setattr(devices.asyncio, 'to_thread', offloop)
    monkeypatch.setattr(devices.asyncio, 'wait', brief_wait)
    camera = asyncio.create_task(devices.camera_capture(Media(), hub, SimpleNamespace(pose=Pose())))
    try:
        await until(lambda: hub.camera_fault == 'camera_read_timeout')
        await asyncio.sleep(.04)
        assert len(calls) == 1
        assert hub.video_snapshot() is None
        camera.cancel()
        await asyncio.sleep(.01)
        assert not camera.done()  # Cannot release ownership while native read persists.
        gate.set()
        with pytest.raises(asyncio.CancelledError):
            await camera
    finally:
        gate.set()
        if not camera.done():
            camera.cancel()
        await asyncio.gather(camera, return_exceptions=True)


def test_remote_clear_retries_one_transport_failure_on_a_fresh_connection(gst):
    first, second = Connection(error=TimeoutError()), Connection()
    pending = iter((first, second))
    opened = []
    def factory(*args, **kwargs):
        connection = next(pending)
        opened.append(connection)
        return connection
    clear = devices.VerifiedPlayerClear(audio(), 'robot.invalid', connection_factory=factory)
    clear()
    assert clear.confirmed and opened == [first, second]
    assert first.closed and second.closed
