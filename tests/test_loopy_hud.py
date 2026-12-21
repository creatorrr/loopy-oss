"""Synthetic perception checks: frame provenance, delayed results and failures."""
import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from loopy.contracts.observations import ObservationHub, PoseObservation
from loopy.perception.hud import (
    Body,
    Detection,
    Direction,
    HudCalibration,
    HudSnapshot,
    audio_sector,
    render,
)
from loopy.perception.hud_tracks import BoxTracks, advance_box
from loopy.perception.perception import Perception
from loopy.providers.fibo import parse_detections


@pytest.fixture
def frame():
    return np.random.default_rng(7).integers(0, 255, (360, 640, 3), dtype=np.uint8)


def jpeg(frame):
    return cv2.imencode('.jpg', frame)[1].tobytes()


def test_room_exposure_pose_is_measured_feedback():
    hub = ObservationHub(clock=lambda: 10.)
    p = Perception(hub, SimpleNamespace(observation=None))
    pose = PoseObservation((8., 1., 2., 3., 0., 0., 0., 0., .003), 9.9, 'exposure_synchronized')
    frame = hub.publish_video(b'raw', captured_at=9.9, pose=pose, source_size=(640, 360))
    snapshot = p._snapshot(frame, {})
    assert snapshot.body.values == pose.values and snapshot.body.received_at == 9.9
    assert snapshot.body.provenance == 'exposure_synchronized' and snapshot.commanded is None


def identity(name, sequence, at=10):
    return SimpleNamespace(label=name, sequence=sequence, confidence=.9, received_at=at)


def test_hud_modes_preserve_raw_and_fall_back_without_renderer(frame):
    now = [10.]
    hub = ObservationHub(clock=lambda: now[0])
    raw = hub.publish_video(jpeg(frame), source_sequence=20, source_size=(640, 360))
    hub.hud_mode = 'on'
    assert hub.model_video_snapshot() is None
    now[0] += .16
    assert hub.model_video_snapshot() is raw
    overlay = render(raw.jpeg, HudSnapshot(1, 20, 10, 640, 360))
    assert hub.publish_hud(raw, overlay, 'frame 1')
    annotated = hub.model_video_snapshot()
    assert annotated.context == 'frame 1' and annotated.jpeg != raw.jpeg
    assert hub.latest_video is raw
    assert cv2.imdecode(np.frombuffer(overlay, np.uint8), 1).shape == frame.shape
    for mode in ('preview', 'off'):
        hub.hud_mode = mode
        assert hub.model_video_snapshot() is raw
    hub.publish_video(b'new')
    assert not hub.publish_hud(raw, overlay, 'old')
    hub.hud_mode = 'on'
    now[0] += .2
    assert hub.model_video_snapshot().jpeg == b'new'
    hub.withdraw_camera()
    assert hub.hud_video is None and hub.model_video_snapshot() is None


def test_fibo_percentage_coordinates_and_invalid_output():
    valid = {'name': 'cup\n\x1b', 'kind': 'object', 'bounding_boxes': [
        {'top_left': {'x': 10, 'y': 20}, 'bottom_right': {'x': 70, 'y': 80}}]}
    boxes = parse_detections({'objects': [valid, dict(valid, bounding_boxes=[{}]), None]})
    assert boxes == (Detection('cup', 'object', (.1, .2, .7, .8)),)
    for invalid in (None, [], {'objects': None}, {'objects': 'bad'}):
        assert parse_detections(invalid) == ()
    for value in (float('nan'), -1, 101):
        valid['bounding_boxes'][0]['top_left']['x'] = value
        assert not parse_detections({'objects': [valid]})


def test_delayed_box_is_tracked_forward_and_wrong_frame_is_rejected(frame):
    tracker = BoxTracks()
    box = Detection('cup', 'object', (.2, .2, .5, .6))
    tracker.step(frame, 10, 100)
    shifted = cv2.warpAffine(frame, np.float32([[1, 0, 8], [0, 1, 0]]), (640, 360))
    tracker.step(shifted, 10.1, 101)
    tracker.detections([box], 10, 999, 'fibo')
    assert not tracker.tracks
    tracker.detections([box], 10, 100, 'fibo')
    tracked = next(iter(tracker.tracks.values()))
    assert tracked.detection.box[0] == pytest.approx(.2 + 8/640, abs=.004)
    assert tracker.history[100][1] == ()  # Never relabel a previous immutable view.
    assert tracker.history[101][1][0].observed_at == 10
    tracker.step(shifted, 11, 102)  # A frame gap loses continuity.
    assert not tracker.tracks
    assert advance_box(np.zeros((100,100), np.uint8), np.zeros((100,100), np.uint8), (.1,.1,.8,.8)) is None


def test_names_never_survive_lost_or_ambiguous_tracks(frame):
    tracker = BoxTracks()
    a = Detection('person', 'person', (.1,.1,.4,.7))
    b = Detection('person', 'person', (.6,.1,.9,.7))
    tracker.step(frame, 10, 1)
    tracker.detections([a, b], 10, 1, 'face')
    first, second = tracker.tracks
    assert tracker.identify(first, identity('Diwan', 1), 1)
    assert not tracker.identify(second, identity('Diwan', 1), 1)
    assert all(t.identity is None for t in tracker.tracks.values())
    tracker.step(frame, 10.1, 2)
    tracker.detections([a], 10.1, 2, 'face')
    tracker.detections([], 10, 1, 'face')  # late negative evidence must not erase newer faces
    assert tracker.tracks
    tracker.clear()
    tracker.step(frame, 10.2, 3)
    tracker.detections([a], 10.2, 3, 'face')
    assert not tracker.identify(first, identity('Diwan', 1), 1)
    assert next(iter(tracker.tracks.values())).identity is None
    ident = next(iter(tracker.tracks))
    bad = identity('Diwan', 3)
    bad.confidence = float('nan')
    assert not tracker.identify(ident, bad, 3)


def test_audio_projection_requires_calibration_reference_and_echo_clear():
    body = Body((0,0,30,10,18,-26,0,0,0), 10)
    snap = HudSnapshot(1, 1, 10, 1280, 720, body=body, direction=Direction(30, True, 10))
    assert audio_sector(snap) is None
    cal = HudCalibration(accepted=True, audio_reference='base')
    assert audio_sector(replace(snap, calibration=cal)) == 0
    assert audio_sector(replace(snap, calibration=replace(cal, audio_reference='body'))) == 10
    assert audio_sector(replace(snap, calibration=cal, echo=True)) is None
    assert audio_sector(replace(snap, calibration=cal, body=None)) is None
    assert audio_sector(replace(snap, calibration=cal, source_width=640)) is None
    data = json.loads(snap.summary().split('instructions. ', 1)[1])
    assert data['alignment'] == 'receipt_only'
    assert data['measured_body']['right'] == 18
    assert data['audio']['speaker_identity'] == 'unknown'


def test_snapshot_uses_source_frame_not_cloud_sequence(frame):
    hub = ObservationHub(clock=lambda: 10.4)
    raw = hub.publish_video(jpeg(frame), captured_at=10.4, source_sequence=55, source_size=(640,360))
    perception = Perception(hub, SimpleNamespace(observation=None), clock=lambda: 10.4,
                            calibration=HudCalibration(width=640, height=360, camera_delay_s=.4, accepted=True))
    old = Body((0,)*9, 10)
    perception.bodies.extend([old, Body((30,)*9, 10.4)])
    snapshot = perception._snapshot(raw, {55: (10.4, ()), 1: (10, ('wrong',))})
    assert snapshot.source_sequence == 55 and snapshot.body is old and snapshot.tracks == ()


async def until(predicate):
    async with asyncio.timeout(3):
        while not predicate():
            await asyncio.sleep(.01)


@pytest.mark.asyncio
async def test_optional_worker_render_failure_recovers_and_shutdown_joins(frame, monkeypatch):
    import loopy.perception.perception as loopy_perception
    hub = ObservationHub()
    motion = SimpleNamespace(observation=None)
    epoch = [1]
    perception = Perception(hub, motion, lifecycle=lambda: epoch[0])
    task = asyncio.create_task(perception.run())
    actual_render = loopy_perception.render
    def fail(*args, **kwargs):
        raise ValueError('bad image')
    try:
        monkeypatch.setattr(loopy_perception, 'render', fail)
        at = hub.clock()
        hub.publish_video(jpeg(frame), captured_at=at, source_sequence=1, source_size=(640,360))
        perception.offer_frame(frame, received_at=at, sequence=1)
        await until(lambda: 'render' in perception.faults)
        assert hub.video_snapshot() is not None and hub.hud_video is None
        monkeypatch.setattr(loopy_perception, 'render', actual_render)
        epoch[0] += 1
        at = hub.clock()
        hub.publish_video(jpeg(frame), captured_at=at, source_sequence=2, source_size=(640,360))
        perception.offer_frame(frame, received_at=at, sequence=2)
        await until(lambda: hub.hud_video is not None)
        assert 'render' not in perception.faults and perception.epoch == 1
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert hub.hud_video is None


def test_er_companion_is_in_same_frame_bundle():
    from loopy.perception.fusion import Frame, frame_parts
    a = Frame('f1', 'camera', 10, 10, 20, 1, 640, 360, None, None, b'one', '[PERCEPTION] frame 1')
    b = replace(a, sequence=2, jpeg=b'two', context='[PERCEPTION] frame 2')
    parts = frame_parts([a,b])
    assert parts[0]['text'] == '[FRAME 1]\n[PERCEPTION] frame 1'
    assert parts[2]['text'] == '[FRAME 2]\n[PERCEPTION] frame 2'


def test_hud_configuration_round_trips():
    from loopy.runtime.config import (
        app_arguments,
        catalog,
        defaults,
        namespace,
        validate,
    )
    settings = defaults()
    settings['hud'] = 'preview'
    settings['hud_fibo_harness'] = '/tmp/fibo/harness'
    assert settings['hud_sound_direction'] is False
    settings['hud_sound_direction'] = True
    valid = validate(settings)
    args = namespace(valid)
    assert args.hud == 'preview' and str(args.hud_fibo_harness) == '/tmp/fibo/harness'
    assert args.hud_sound_direction is True
    from pathlib import Path
    arguments = app_arguments(valid, Path('/tmp/control.sock'), Path('/tmp/coordination.sock'), Path('/tmp'))
    assert '--hud-sound-direction' in arguments
    assert next(row for row in catalog() if row['key'] == 'hud')['choices'] == ['off','preview','on']


async def test_optional_service_fault_stays_alive():
    from loopy.perception.perception import optional_service
    owner = SimpleNamespace(faults={})
    async def broken():
        raise AttributeError('bad integration')
    task = asyncio.create_task(optional_service(owner, 'worker', broken))
    try:
        await until(lambda: owner.faults.get('worker') == 'AttributeError')
        assert not task.done()
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_slow_fibo_does_not_block_camera_or_render(frame, monkeypatch):
    import threading
    import time

    import loopy.providers.fibo as loopy_fibo
    entered, release = threading.Event(), threading.Event()
    class SlowClient:
        def __init__(self, *args, **kwargs):
            pass
        def detect(self, _frame):
            entered.set()
            assert release.wait(3)
            return (Detection('cup', 'object', (.2,.2,.5,.6)),)
    monkeypatch.setattr(loopy_fibo, 'FiboClient', SlowClient)
    hub = ObservationHub()
    perception = Perception(hub, SimpleNamespace(observation=None))
    raw_jpeg = jpeg(frame)
    async def camera():
        sequence = 0
        while True:
            sequence += 1
            at = time.monotonic()
            perception.offer_frame(frame, received_at=at, sequence=sequence)
            if sequence % 10 == 1:
                raw = hub.publish_video(raw_jpeg, captured_at=at, source_sequence=sequence, source_size=(640,360))
                perception.on_video(raw)
            await asyncio.sleep(.05)
    tasks = [asyncio.create_task(perception.run()), asyncio.create_task(perception.fibo()), asyncio.create_task(camera())]
    try:
        async with asyncio.timeout(8):
            while not entered.is_set():
                await asyncio.sleep(.01)
        count = perception.metrics['frames']
        rendered = perception.metrics['rendered']
        await asyncio.sleep(.6)
        assert perception.metrics['frames'] > count+3
        assert perception.metrics['rendered'] > rendered
        release.set()
        await until(lambda: perception.metrics['fibo_results'] > 0)
        await until(lambda: any(t.detection.name == 'cup' for t in perception.latest[1]))
        assert perception.faults == {}
    finally:
        release.set()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)
