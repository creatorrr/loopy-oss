import asyncio
import hashlib
import json
import threading
from pathlib import Path

import numpy as np
import pytest

from loopy.behavior.wake import PHRASE, WakeService, validate_manifest


class Detector:
    def __init__(self, score=None):
        self.score, self.calls, self.resets = score, [], 0
    def reset(self):
        self.resets += 1
    def feed(self, samples):
        self.calls.append((threading.get_ident(), samples.copy()))
        return self.score


async def until(predicate):
    async with asyncio.timeout(2):
        while not predicate():
            await asyncio.sleep(0.001)


@pytest.mark.asyncio
async def test_missing_custom_weights_has_manual_retention_but_no_detector():
    async def wake(event):
        raise AssertionError("Manual fallback must not claim detection")
    service = WakeService(None, wake)
    await service.start()
    service.set_listening(True)
    assert not service.status()["available"]
    service.retain()
    service.offer(np.ones(320, np.float32) * .2, 5., 1)
    audio = service.take_audio()
    assert len(audio) == 1 and len(audio[0].pcm) == 640
    assert service.take_audio() == ()
    await service.close()


@pytest.mark.asyncio
async def test_wake_is_off_loop_once_and_retains_first_request():
    events = []
    async def wake(event):
        events.append(event)
    detector = Detector(.95)
    service = WakeService(detector, wake)
    await service.start()
    service.set_listening(True)
    original = np.ones(320, np.float32) * .2
    service.offer(original, 5., 1)
    original[:] = 0
    await until(lambda: len(events) == 1)
    for sequence in range(2, 8):
        service.offer(np.ones(320, np.float32) * .1, 5. + (sequence - 1) * .02, sequence)
    assert len(events) == 1 and events[0].phrase == PHRASE
    assert detector.calls[0][0] != threading.get_ident()
    assert np.all(detector.calls[0][1] == .2)
    audio = service.take_audio()
    assert [a.sequence for a in audio] == list(range(1, 8))
    await service.close()
    assert not service.status()["worker_pending"]


@pytest.mark.asyncio
async def test_self_echo_and_debounce_do_not_replay_buffered_words():
    now, events = [10.], []
    async def wake(event):
        events.append(event)
    detector = Detector(.95)
    service = WakeService(detector, wake, clock=lambda: now[0])
    await service.start()
    service.set_listening(True)
    assert not service.offer(np.zeros(320), 1., 1, speaking=True)
    now[0] += .3
    assert not service.offer(np.zeros(320), 1.02, 2)
    now[0] += .3
    assert service.offer(np.zeros(320), 1.04, 3)
    await until(lambda: len(events) == 1)
    service.set_listening(True)
    assert not service.offer(np.zeros(320), 1.06, 4)
    now[0] += 2.1
    service.offer(np.zeros(320), 1.08, 5)
    await until(lambda: len(events) == 2)
    assert detector.resets == 2
    await service.close()


@pytest.mark.asyncio
async def test_sequence_gap_resets_embedding_window_and_retention():
    async def wake(event):
        pass
    detector = Detector()
    service = WakeService(detector, wake)
    await service.start()
    service.set_listening(True)
    service.offer(np.zeros(320), 1., 1)
    await until(lambda: len(detector.calls) == 1)
    service.offer(np.zeros(320), 1.04, 3)
    await until(lambda: len(detector.calls) == 2)
    assert detector.resets == 2
    service.retain()
    service.offer(np.zeros(320), 1.08, 5)
    assert service.status()["retention_overflow"]
    assert service.take_audio() == ()
    await service.close()


@pytest.mark.asyncio
async def test_post_wake_retention_overflow_discards_partial_request():
    async def wake(event):
        pass
    service = WakeService(None, wake, pre_roll_s=0, retention_s=.1)
    await service.start()
    service.retain()
    for i in range(10):
        service.offer(np.zeros(320), i * .02, i)
    assert service.status()["retained_seconds"] <= .1
    assert service.status()["retention_overflow"]
    assert service.take_audio() == ()
    await service.close()


@pytest.mark.asyncio
async def test_speaker_gate_during_open_marks_retained_request_incomplete():
    async def wake(event):
        pass
    service = WakeService(None, wake)
    await service.start()
    service.retain()
    service.offer(np.ones(320, dtype=np.float32) * .1, 1., 1)
    service.offer(np.zeros(320), 1.02, 2, speaking=True)
    assert service.status()["retention_overflow"]
    assert service.take_audio() == ()
    await service.close()


@pytest.mark.asyncio
async def test_blocked_inference_has_bounded_queue_and_late_hit_is_revoked():
    started, release = threading.Event(), threading.Event()
    events = []
    class Blocked(Detector):
        def feed(self, samples):
            started.set()
            release.wait(2)
            return .99
    async def wake(event):
        events.append(event)
    service = WakeService(Blocked(), wake, queue_frames=2, close_timeout=.01)
    await service.start()
    service.set_listening(True)
    try:
        service.offer(np.zeros(320), 1., 1)
        await until(started.is_set)
        for i in range(2, 12):
            service.offer(np.zeros(320), 1. + (i - 1) * .02, i)
        assert service.queue.qsize() <= 2 and service.overruns > 0
        await service.close()
        assert service.status()["worker_pending"]
        assert events == []
    finally:
        release.set()
        await until(lambda: not service.status()["worker_pending"])
    assert events == []


def manifest_files(tmp_path: Path):
    model = tmp_path / "hey_loopy.onnx"
    model.write_bytes(b"test-model")
    data = {"phrase": PHRASE, "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
            "threshold": .65, "recall": .9, "fpph": .1}
    manifest = tmp_path / "hey_loopy.json"
    manifest.write_text(json.dumps(data))
    return model, manifest, data


@pytest.mark.parametrize("change", [{"phrase": "hey livekit"}, {"sha256": "bad"},
                                    {"threshold": .01}, {"recall": .5}, {"fpph": 4.},
                                    {"threshold": float("nan")}])
def test_manifest_refuses_wrong_phrase_weights_and_bad_operating_point(tmp_path, change):
    model, manifest, data = manifest_files(tmp_path)
    assert validate_manifest(model, manifest)["threshold"] == .65
    data.update(change)
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        validate_manifest(model, manifest)


@pytest.mark.parametrize("flags", [{"stage": "candidate"}, {"evaluation_only": True},
                                  {"stage": "heldout_evaluated", "evaluation_only": True}])
def test_candidate_flags_require_trial_without_mutating_evidence(tmp_path, flags):
    model, manifest, data = manifest_files(tmp_path)
    data.update(flags)
    manifest.write_text(json.dumps(data))
    before = manifest.read_bytes()
    with pytest.raises(ValueError, match="--wake-trial"):
        validate_manifest(model, manifest)
    assert validate_manifest(model, manifest, candidate=True)["threshold"] == .65
    assert manifest.read_bytes() == before


@pytest.mark.parametrize("value", ["false", 0, None])
def test_malformed_candidate_flag_rejected_even_in_trial(tmp_path, value):
    model, manifest, data = manifest_files(tmp_path)
    data["evaluation_only"] = value
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="boolean"):
        validate_manifest(model, manifest, candidate=True)


def test_status_exposes_trial_and_frozen_model_identity():
    detector = Detector()
    detector.evaluation, detector.threshold = True, .925
    detector.manifest = {"sha256": "test-sha"}
    service = WakeService(detector, lambda _: None)
    status = service.status()
    assert status["trial"] and status["model_status"] == "candidate_trial"
    assert status["model_sha256"] == "test-sha" and status["threshold"] == .925
    assert not WakeService(None, lambda _: None).status()["trial"]
    detector.evaluation = False
    detector.manifest['stage'] = 'operator_accepted'
    assert WakeService(detector, lambda _: None).status()['model_status'] == 'operator_accepted'
