from dataclasses import FrozenInstanceError

import pytest

from loopy.contracts.observations import ObservationHub, PoseObservation


def test_shared_snapshot_immutable_latest_only_and_audio_sequence_independent():
    now = [5.0]
    hub = ObservationHub(clock=lambda: now[0])
    original = bytearray(b'jpeg')
    frame = hub.publish_video(original)
    original[0] = 0
    assert frame.jpeg == b'jpeg'
    assert frame.capture_provenance == 'receipt_estimate'
    with pytest.raises(FrozenInstanceError):
        frame.sequence = 2
    assert hub.publish_audio(bytes(320)).sequence == 1
    now[0] = 6
    replacement = hub.publish_video(b'new')
    assert hub.video_snapshot() is replacement
    assert hub.publish_audio(bytes(320)).sequence == 2
    assert frame.jpeg == b'jpeg'


def test_freshness_uses_capture_estimate_before_encoding_and_never_invents_pose():
    hub = ObservationHub(clock=lambda: 10.)
    pose = PoseObservation((0, 1, 2), 9.5)
    frame = hub.publish_video(b'jpeg', captured_at=7., pose=pose)
    assert frame.received_at == 10.
    assert frame.captured_at == 7.
    assert frame.capture_provenance == 'receipt_estimate'
    assert not frame.pose_at_exposure
    assert hub.video_snapshot(max_age=2.) is None
    assert hub.video_snapshot(max_age=3.) is frame


def test_actual_synchronized_pose_requires_both_explicit_provenances():
    hub = ObservationHub(clock=lambda: 10.)
    pose = PoseObservation((0, 0, 0), 9., 'exposure_synchronized')
    estimated = hub.publish_video(b'a', captured_at=9., pose=pose)
    assert not estimated.pose_at_exposure
    sensed = hub.publish_video(b'b', captured_at=9., pose=pose, capture_provenance='sensor_monotonic')
    assert sensed.pose_at_exposure
    assert not hub.publish_video(b'c', captured_at=9.1, pose=pose,
                                 capture_provenance='sensor_monotonic').pose_at_exposure


def test_late_frame_does_not_replace_newer_one_and_camera_withdraws():
    hub = ObservationHub(clock=lambda: 10.)
    newest = hub.publish_video(b'new', captured_at=9.)
    older = hub.publish_video(b'old', captured_at=8.)
    assert older.sequence > newest.sequence
    assert hub.latest_video is newest
    hub.withdraw_camera('capture_failed')
    assert hub.video_snapshot() is None
    assert hub.camera_fault == 'capture_failed'
    hub.publish_video(b'recovered')
    assert hub.camera_fault is None


def test_observation_bounds_and_future_timestamps_rejected():
    hub = ObservationHub(clock=lambda: 1., max_jpeg_bytes=4, max_audio_seconds=.1)
    with pytest.raises(ValueError):
        hub.publish_video(b'large')
    with pytest.raises(ValueError):
        hub.publish_video(b'ok', captured_at=2.)
    with pytest.raises(ValueError):
        hub.publish_audio(b'x')
    with pytest.raises(ValueError):
        hub.publish_audio(bytes(3202))
    with pytest.raises(ValueError):
        hub.publish_video(b'ok', capture_provenance='sensor_monotonic')
