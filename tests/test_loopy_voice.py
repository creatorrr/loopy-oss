"""Offline voice matching, uncertainty, bounded buffering and lifecycle checks."""
import asyncio
from dataclasses import replace

import numpy as np
import pytest

from loopy.contracts.observations import ObservationHub
from loopy.perception.dashboard import DisplayAliases
from loopy.perception.diarization import Diarization, SpeakerActivity, SpeakerSpan
from loopy.perception.voice import MODEL_SHA, VoiceGallery, VoiceRecognition


def vector(i=0):
    a = np.zeros(256, dtype=np.float32)
    a[i] = 1
    return a


def gallery(other=False):
    rows = [{'name': 'Diwank', 'embeddings': [vector().tolist()] * 3}]
    if other:
        rows.append({'name': 'Other', 'embeddings': [vector(1).tolist()] * 3})
    return VoiceGallery({'version': 1, 'model_sha256': MODEL_SHA, 'profiles': rows})


def activity(start, end, overlap=False):
    spans = [SpeakerSpan('D1-S1', start, end, .9)]
    if overlap:
        spans.append(SpeakerSpan('D1-S2', start, end, .55))
    return SpeakerActivity(1, start, end, end, tuple(spans))


def test_profiles_validate_model_numbers_and_unknown_margin():
    g = gallery(True)
    assert g.match(vector())[0] == 'Diwank'
    assert g.match(vector(2))[0] is None
    assert g.match(vector()+vector(1))[0] is None
    with pytest.raises(ValueError):
        g.match(np.full(256, np.nan))
    with pytest.raises(ValueError):
        VoiceGallery({'version': 1, 'model_sha256': 'different', 'profiles': []})
    with pytest.raises(ValueError):
        VoiceGallery({'version': 1, 'model_sha256': MODEL_SHA,
                      'profiles': [{'name': '\x1b[31m', 'embeddings': [vector().tolist()]*3}]})


def test_two_windows_required_unknown_revokes_and_ttl():
    now = [3.]
    r = VoiceRecognition(gallery(), clock=lambda: now[0])
    r.reset(1)
    r.accept('D1-S1', 1, 3, vector())
    assert not r.identities(3)
    now[0] = 6
    r.accept('D1-S1', 1, 6, vector())
    assert r.identities(6)[0].name == 'Diwank'
    assert not r.identities(17)
    r.accept('D1-S1', 1, 6, vector(1))
    assert not r.identities(6)
    r.accept('D1-S1', 1, 6, None)
    assert not r.candidates


def test_robot_speech_invalidates_first_inflight_window_without_known_slot():
    r = VoiceRecognition(gallery(), clock=lambda: 3)
    r.reset(1)
    r.feed(b'\x01\x00'*48000, 0, False)
    r.observe(activity(0, 3))
    r.pending.pop('D1-S1')  # worker is in flight, before the first candidate exists
    r.buffers.clear()
    r.feed(b'\x01\x00'*1600, 3, True)
    r.accept('D1-S1', 1, 3, vector())
    assert not r.candidates


def test_bounded_sample_clock_selection_and_overlap():
    r = VoiceRecognition(gallery(), clock=lambda: 6)
    r.reset(1)
    pcm = b'\x01\x00'*48000
    r.feed(pcm, 0, False)
    r.observe(activity(0, 3))
    assert r.pending['D1-S1'][1] == pcm
    r.observe(activity(3, 3.5, True))
    assert not r.pending and not r.buffers
    r.accept('D1-S1', 1, 3, vector())  # completion after overlap must not revive it
    assert not r.candidates
    for i in range(100):
        r.feed(b'\x01\x00'*16000, i, False)
    assert len(r.audio) <= 13
    assert r.segment(0, 1) is None
    assert r.segment(97, 98) == b'\x01\x00'*16000


def test_echo_gap_and_generation_invalidate_identity():
    r = VoiceRecognition(gallery(), clock=lambda: 6)
    r.reset(1)
    r.accept('D1-S1', 1, 3, vector())
    r.accept('D1-S1', 1, 6, vector())
    assert r.matches
    r.feed(b'\x01\x00'*1600, 6, True)
    assert not r.matches and not r.candidates
    r.accept('D1-S1', 1, 6, vector())
    assert not r.candidates
    r.reset(2)
    r.accept('D1-S1', 1, 6, vector())
    assert not r.matches
    r.feed(b'\x01\x00'*16000, 0, False)
    r.feed(b'\x01\x00'*16000, 2, False)
    assert r.segment(.5, 2.5) is None


def test_names_flow_to_hud_and_revert_without_face_association():
    r = VoiceRecognition(gallery(), clock=lambda: 6)
    r.reset(1)
    r.accept('D1-S1', 1, 3, vector())
    r.accept('D1-S1', 1, 6, vector())
    a = replace(activity(5, 6), identities=r.identities(6))
    aliases = DisplayAliases()
    assert dict(aliases.voice_labels(a)) == {'D1-S1': 'Diwank'}
    assert 'Diwank' in aliases.voice_context(a)
    assert a.data()['face_association'] == 'unknown'
    assert dict(aliases.voice_labels(replace(a, identities=()))) == {'D1-S1': 'Voice 1'}


def test_diarization_resets_voice_associations():
    r = VoiceRecognition(gallery(), clock=lambda: 6)
    d = Diarization(ObservationHub(), voice=r, clock=lambda: 6)
    d.sync()
    r.accept('D1-S1', d.generation, 3, vector())
    r.accept('D1-S1', d.generation, 6, vector())
    assert r.matches
    d.reset()
    assert r.generation == d.generation and not r.matches
    assert d.status()['voice_recognition']['profiles'] == ['Diwank']


async def test_slow_inference_cannot_publish_across_reset_and_closes():
    entered, release = asyncio.Event(), asyncio.Event()
    class Fake:
        closed = False
        async def start(self):
            pass
        async def embed(self, pcm):
            entered.set()
            await release.wait()
            return vector()
        async def close(self):
            self.closed = True
    worker = Fake()
    r = VoiceRecognition(gallery(), clock=lambda: 3, worker_factory=lambda: worker)
    r.reset(1)
    r.feed(b'\x01\x00'*48000, 0, False)
    r.observe(activity(0, 3))
    task = asyncio.create_task(r.run())
    await asyncio.wait_for(entered.wait(), 1)
    r.reset(2)
    release.set()
    await asyncio.sleep(.02)
    assert not r.matches and not r.candidates
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert worker.closed


def test_capture_reads_live_wav_despite_unfinalized_header(tmp_path):
    import wave

    from tools.calibration.loopy_voice_capture import read_pcm
    path = tmp_path/'live.wav'
    with path.open('wb') as raw:
        wav = wave.open(raw, 'wb')
        wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        wav.writeframesraw(b'\x01\x00'*320)
        wav.writeframesraw(b'\x02\x00'*320)
        raw.flush()
        assert read_pcm(path, 320, 320) == b'\x02\x00'*320
        with pytest.raises(EOFError):
            read_pcm(path, 640, 1)
        wav.close()


def test_voice_configuration_round_trip_and_optional_failure(tmp_path):
    from loopy.runtime.config import (
        app_arguments,
        defaults,
        effective,
        namespace,
        validate,
    )
    settings = defaults() | {'diarization': 'on', 'voice_gallery': str(tmp_path/'voices.json')}
    validated = validate(settings)
    assert namespace(validated).voice_gallery == tmp_path/'voices.json'
    args = app_arguments(validated, tmp_path/'control', tmp_path/'coord', tmp_path)
    assert '--voice-gallery' in args
    assert effective(validated, {'voice_gallery': {}})['voice_gallery'] is None
    assert effective(validated, {'diarization': {}})['voice_gallery'] is None
    with pytest.raises(ValueError):
        validate(settings | {'diarization': 'off'})


@pytest.mark.parametrize('change', [{'sequence': 4}, {'offset': 999},
                                   {'captured_at': 2.}, {'file': 'other.wav'}])
def test_capture_restarts_without_splicing_discontinuous_audio(change):
    from tools.calibration.loopy_voice_capture import ContinuousClip
    clip = ContinuousClip()
    row = dict(sequence=1, offset=0, captured_at=1., samples=320, file='mic.wav')
    clip.add(row, b'a'*640)
    next_row = row | dict(sequence=2, offset=320, captured_at=1.02)
    clip.add(next_row | change, b'b'*640)
    assert clip.restarts == 1
    assert clip.data == b'b'*640
    assert len(clip.frames) == 1


def test_capture_keeps_continuous_audio():
    from tools.calibration.loopy_voice_capture import ContinuousClip
    clip = ContinuousClip()
    for i in range(3):
        clip.add(dict(sequence=i+1, offset=i*320, captured_at=1+i*.02,
                      samples=320, file='mic.wav'), b'a'*640)
    assert len(clip.data) == 1920 and clip.restarts == 0
