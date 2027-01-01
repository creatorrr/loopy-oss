"""Offline ordering, loss, echo and lifecycle tests; no model or robot required."""
import asyncio
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from loopy.contracts.observations import AudioObservation, ObservationHub
from loopy.perception.diarization import Diarization
from loopy.perception.hud import HudSnapshot
from loopy.perception.voice import VoiceIdentity


def audio(seq, at=10., duration=.02):
    return AudioObservation(seq, b'\1\0' * round(duration*16000), at, at+duration, 'receipt_estimate')


def reply(spans=None):
    return {'chunks': [{'start': 0, 'end': .24, 'spans': spans if spans is not None else
                       [[0, 0, .24, .9], [1, .08, .24, .8]]}]}


def test_continuity_overlap_expiration_and_id_namespaces():
    now = [10.5]
    d = Diarization(ObservationHub(), clock=lambda: now[0])
    d.offer(audio(1))
    gen = d.generation
    d.accept(reply(), gen, 10, 5120)
    result = d.recent()
    assert [s.speaker for s in result.spans] == [f'D{gen}-S1', f'D{gen}-S2']
    assert result.data()['face_association'] == 'unknown'
    d.offer(audio(2, 10.02))
    assert d.generation == gen
    now[0] = 13
    assert d.recent() is None
    d.offer(audio(4, 10.04))
    assert d.generation > gen and d.recent() is None
    d.accept(reply(), gen, 10, 5120)  # delayed completion cannot repopulate old IDs
    assert not d.history


def test_whose_words_those_were_is_asked_about_the_time_in_which_they_were_said():
    """The text of a line comes two to three and a half seconds after its voice, when nobody may have spoken for a while. Whoever is not known then is
    taken at their word about a name."""
    from loopy.providers.talk_notes import TalkNotes
    from loopy.runtime.host import LoopyHost
    now, names = [10.5], (VoiceIdentity('D1-S1', 'Ada', .6, 10.24, 11., 'x'),)
    d = Diarization(ObservationHub(), clock=lambda: now[0], voice=SimpleNamespace(reset=lambda generation: None, observe=lambda value: None, identities=lambda at: names))
    d.offer(audio(1))
    d.accept(reply([[0, 0, .24, .9]]), d.generation, 10, 5120)
    now[0] = 13.
    host = SimpleNamespace(hub=SimpleNamespace(diarization=d), talk=TalkNotes(), withdraw_talk=lambda utterances: None)
    for k, said in enumerate((None, (9.5, 10.4), (11., 12.))):
        LoopyHost._write_talk(host, False, str(k), now[0], dict(text="I'm Eve.", said=said))
    assert [t.who for t in host.talk.turns] == ["", "Ada", ""]
    assert d.between(10.1, 10.2).spans[0].end == 10.2


def test_weak_secondary_voice_is_not_published_but_raw_history_remains():
    d = Diarization(ObservationHub(), clock=lambda:10.5)
    d.offer(audio(1))
    d.accept(reply([[0,0,.24,.951], [1,.07,.24,.548]]), d.generation,10,5120)
    assert len(d.history[-1].spans) == 2
    assert [s.speaker for s in d.recent().spans] == [f'D{d.generation}-S1']
    # Strong overlap is retained; the policy is not a one-speaker cap.
    other = Diarization(ObservationHub(), clock=lambda:10.5)
    other.offer(audio(1))
    other.accept(reply(),other.generation,10,5120)
    assert len(other.recent().spans) == 2


def test_lifecycle_echo_and_malformed_outputs():
    active, epoch = [True], [0]
    d = Diarization(ObservationHub(), active=lambda: active[0], lifecycle=lambda: epoch[0], clock=lambda: 10.5)
    d.offer(audio(1))
    gen = d.generation
    d.echoes.append((10.1, 10.2))
    d.accept(reply(), gen, 10, 5120)
    assert not d.recent().spans
    d.echoes.clear()
    d.history.clear()
    for spans in ([[8, 0, .24, .9]], [[0, 0, .24, float('nan')]], [[0, -.1, .2, .8]]):
        with pytest.raises(ValueError):
            d.accept(reply(spans), gen, 10, 5120)
    epoch[0] = 1
    d.accept(reply(), gen, 10, 5120)
    assert not d.history
    active[0] = False
    d.offer(audio(2))
    assert not d.queue and d.recent() is None


def test_overflow_resets_instead_of_splicing_audio_and_echo_masks():
    d = Diarization(ObservationHub(), clock=lambda: 10, echo=lambda: True)
    for i in range(60):
        d.offer(audio(i+1, 10+i*.02))
    assert len(d.queue) <= 50 and d.resets >= 2
    assert all(masked for _, masked in d.queue)


async def test_slow_worker_does_not_block_ingress_and_late_result_is_rejected():
    entered, release = asyncio.Event(), asyncio.Event()
    class Fake:
        closed = False
        async def start(self): pass
        async def infer(self, pcm, reset):
            entered.set()
            await release.wait()
            return reply()
        async def close(self): self.closed = True
    worker = Fake()
    d = Diarization(ObservationHub(), clock=lambda: 10.5, worker_factory=lambda: worker)
    task = asyncio.create_task(d.run())
    try:
        while d.state != 'listening':
            await asyncio.sleep(0)
        d.offer(audio(1, duration=.32))
        await asyncio.wait_for(entered.wait(), 1)
        gen = d.generation
        for i in range(60):
            d.offer(audio(i+2, 10.32+i*.02))
        assert d.generation > gen and not d.history
        release.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not d.history
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert worker.closed


async def test_worker_failure_is_optional_and_closes_owned_child():
    class Broken:
        closed = False
        async def start(self): raise RuntimeError('fixture')
        async def close(self): self.closed = True
    worker = Broken()
    hub = ObservationHub(clock=lambda: 10)
    d = Diarization(hub, clock=lambda: 10, worker_factory=lambda: worker)
    task = asyncio.create_task(d.run())
    try:
        async with asyncio.timeout(1):
            while d.fault is None:
                await asyncio.sleep(0)
        assert worker.closed and d.state == 'unavailable'
        observation = hub.publish_audio(b'\0\0' * 320)
        d.offer(observation)
        assert observation.pcm == b'\0\0' * 320 and not task.done()
        assert d.recent() is None
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def test_preview_never_leaks_into_upstream_hud():
    from types import SimpleNamespace

    from loopy.motion.body import Pose
    from loopy.perception.perception import Perception
    hub = ObservationHub(clock=lambda: 10.5)
    d = Diarization(hub, clock=lambda: 10.5)
    d.offer(audio(1))
    d.accept(reply(), d.generation, 10, 5120)
    raw = hub.publish_video(b'jpeg', captured_at=10.4, source_size=(640, 360))
    p = Perception(hub, SimpleNamespace(pose=Pose()), mode='on', clock=lambda: 10.5)
    assert p._snapshot(raw, {}).speakers is None
    p.mode = 'preview'
    snapshot = p._snapshot(raw, {})
    assert snapshot.speakers is not None and 'recent_speakers' in snapshot.summary()
    assert 'recent_speakers' not in replace(snapshot, echo=True).summary()
    assert HudSnapshot(1, 1, 10, 640, 360).speakers is None


def test_stream_exact_chunk_overlap_and_cache_without_torch():
    from contextlib import nullcontext
    from types import SimpleNamespace

    from tools.diagnostics.loopy_diarization_worker import Stream
    calls = []
    class Processor:
        num_samples_first_audio_chunk = 5160
        num_samples_per_audio_chunk = 5520
        num_mel_frames_per_step = 24
        def audio_chunk_start(self, mel): return mel*160-256
        def __call__(self, samples, **kwargs):
            calls.append(samples.copy())
            return {}
    class Prob:
        shape = (24, 8)
        def __getitem__(self, i): return self
        def sigmoid(self): return self
        def cpu(self): return self
        def numpy(self): return np.tile([.9, .8, 0, 0, 0, 0, 0, 0], (24, 1))
    caches = []
    def model(**kwargs):
        caches.append(kwargs['speaker_cache'])
        return SimpleNamespace(logits=Prob(), speaker_cache=len(caches))
    s = object.__new__(Stream)
    s.processor, s.model, s.torch = Processor(), model, SimpleNamespace(inference_mode=nullcontext)
    s.reset()
    samples = np.arange(16000, dtype='<i2')
    outputs = []
    for offset in range(0, len(samples), 320):
        outputs.extend(s.feed(samples[offset:offset+320].tobytes())['chunks'])
    assert len(outputs) == 3 and caches == [None, 1, 2]
    assert np.allclose(calls[1], samples[3584:9104]/32768)
    assert len(s.buffer) < 5520
    assert outputs[1]['start'] == .24 and len(outputs[1]['spans']) == 2
    s.feed(samples[:100].tobytes(), reset=True)
    assert s.cache is None and s.mel == 0 and len(s.buffer) == 100


def test_config_roundtrip_and_missing_assets(tmp_path):
    from loopy.runtime.app import parser
    from loopy.runtime.config import app_arguments, defaults, effective, namespace
    settings = defaults()
    settings['diarization'] = 'preview'
    assert namespace(settings).diarization_python.name == 'python'
    args = app_arguments(settings, tmp_path/'control', tmp_path/'coord', tmp_path/'traces')
    assert parser().parse_args(args).diarization == 'preview'
    assert effective(settings, {'diarization': {}})['diarization'] == 'off'
