import time
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.motion.motion import FaceTracker, FrameSnapshot
from loopy.perception.attention import Candidate, Observation
from loopy.perception.identity import (
    Association,
    Gallery,
    Identity,
    IdentityReader,
    Reference,
    crop,
)


def box(x=.1):
    return Candidate(x, .1, .4, .5, .95, 0, 0)


def test_crop_rejects_newer_frame_and_does_not_modify_pixels():
    now = time.monotonic()
    frame = np.ones((100, 100, 3), dtype=np.uint8)*90
    frame.setflags(write=False)
    observation = Observation(10, now, (box(),))
    assert crop(FrameSnapshot(11, now, frame), observation, 0) is None
    assert crop(FrameSnapshot(10, now+.1, frame), observation, 0) is None
    assert crop(FrameSnapshot(10, now, frame), observation, 0)
    assert np.all(frame == 90)


def test_latest_snapshot_preserves_sequence_and_is_readonly():
    tracker = FaceTracker()
    now = time.monotonic()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    tracker.offer_frame(frame, received_at=now, sequence=7)
    snap = tracker.get_snapshot()
    assert snap.sequence == 7 and snap.received_at == now
    assert not snap.frame.flags.writeable
    tracker._detected_frame = FrameSnapshot(6, now, frame)
    assert tracker.get_snapshot(detected=True).sequence == 6
    tracker.last_frame = now-1
    tracker._frame = (now-1, frame)
    assert tracker.get_snapshot() is None


def test_identity_misses_and_crossing_do_not_become_new_stranger():
    identity = Identity("a", .9, 7, 1, 2, "gallery", 1)
    track = Association()
    assert track.accept(box(), identity, current_sequence=7, now=2)
    assert track.update((), 2.5) == identity
    assert track.update((box(.11),), 2.6) == identity
    assert track.update((box(.12), box(.14)), 2.7) is None
    assert track.last is None
    assert not track.accept(box(), identity, current_sequence=8, now=3)


async def test_reference_order_and_query_stay_in_memory():
    seen = []
    async def ask(state, questions, **kw):
        seen.append((state, kw))
        return {"answers": {"identity": {"choice": "a", "_read": {"confidence": .92}}},
                "cache": {"prefix_reused_tokens": 123}}
    gallery = Gallery((Reference("a", "a1", b"ref1"), Reference("b", "b1", b"ref2")))
    result = await IdentityReader(SimpleNamespace(ask=ask), gallery).identify(b"query", sequence=9, received_at=0)
    assert [i['id'] for i in seen[0][1]['images']] == ['a1', 'b1', 'QUERY']
    assert result.label == "a" and result.prefix_reused_tokens == 123
    assert not hasattr(result, "jpeg") and not hasattr(result, "image")


async def test_unclear_instead_of_bad_confidence_or_unknown_label():
    gallery = Gallery((Reference("a", "a1", b"ref"),))
    for label, confidence in [("a", .1), ("a", float("nan")), ("b", .99)]:
        async def ask(*_, label=label, confidence=confidence, **__):
            return {"answers": {"identity": {"choice": label, "_read": {"confidence": confidence}}}}
        result = await IdentityReader(SimpleNamespace(ask=ask), gallery).identify(b"query", sequence=1, received_at=0)
        assert result.label == "unclear"


def test_gallery_rejects_git_enrollment(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        Gallery.load(tmp_path/'gallery.json', repo=tmp_path)


def test_gallery_rejects_enrollment_in_another_checkout(tmp_path):
    other = tmp_path/'other-checkout'
    other.mkdir()
    (other/'.git').write_text('gitdir: elsewhere')
    with pytest.raises(ValueError, match="outside"):
        Gallery.load(other/'gallery.json', repo=tmp_path/'app')


async def test_identity_trial_discards_result_after_ambiguous_crossing():
    import asyncio

    from loopy.behavior.behavior import Trace
    from loopy.perception.identity import IdentityTrial
    from loopy.runtime.runtime import Scope, State
    from tests.test_outputs import until

    now = time.monotonic()
    frame = FrameSnapshot(1, now, np.ones((100, 100, 3), dtype=np.uint8))
    motion = SimpleNamespace(observation=Observation(1, now, (box(),)))
    tracker = SimpleNamespace(get_snapshot=lambda **_: frame)
    runtime = SimpleNamespace(snapshot=SimpleNamespace(scope=Scope(1, 0), state=State.ENGAGED), is_current=lambda scope: True)
    start = asyncio.Event()
    cancelled = asyncio.Event()
    async def identify(*_, **__):
        start.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()
    async def close():
        pass
    reader = SimpleNamespace(identify=identify, reads=SimpleNamespace(close=close))
    trial = IdentityTrial(tracker, motion, runtime, reader, trace=Trace())
    task = asyncio.create_task(trial.run())
    try:
        await asyncio.wait_for(start.wait(), 1)
        motion.observation = Observation(2, now+.1, (box(.11), box(.2)))
        await asyncio.wait_for(cancelled.wait(), 1)
        await until(lambda: trial.latest is None)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_ram_face_batch_has_no_image_fields_in_report():
    import base64
    import io
    import json

    from tools.diagnostics.loopy_identity_compare import read_queries, summarize
    row = {'id':'q1','truth':'unknown','condition':'blur','sequence':1,'received_at':0,
           'jpeg_base64':base64.b64encode(b'pixels').decode(), 'untrusted_extra':'do not retain'}
    queries = read_queries(io.StringIO(json.dumps(row)+'\n'))
    assert queries[0][1] == b'pixels'
    assert 'jpeg_base64' not in queries[0][0] and 'untrusted_extra' not in queries[0][0]
    summary = summarize([{**queries[0][0], 'label':'person-a','latency':1}])
    assert summary['false_known_on_strangers'] == 1 and summary['known_precision'] == 0
    with pytest.raises(ValueError):
        read_queries(io.StringIO(json.dumps(row)+'\n'), max_bytes=4)
