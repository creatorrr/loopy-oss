"""Offline voice matching, uncertainty, bounded buffering and lifecycle checks."""
import asyncio
import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from loopy.contracts.observations import ObservationHub
from loopy.perception.dashboard import DisplayAliases
from loopy.perception.diarization import Diarization, SpeakerActivity, SpeakerSpan
from loopy.perception.voice import MODEL_SHA, VoiceGallery, VoiceRecognition


def vector(i=0, less=0., other=2):
    """One that is as like the i-th as 1 less so much."""
    a = np.zeros(256, dtype=np.float32)
    a[i], a[other] = 1 - less, np.sqrt(1 - (1 - less) ** 2)
    return a


def gallery(other=False):
    rows = [{'name': 'Ada', 'embeddings': [vector().tolist()] * 3}]
    if other:
        rows.append({'name': 'Other', 'embeddings': [vector(1).tolist()] * 3})
    return VoiceGallery({'version': 1, 'model_sha256': MODEL_SHA, 'profiles': rows})


def activity(*spans, end=None):
    """(voice, from, until) each, as the diarizer tells them."""
    spans = tuple(SpeakerSpan(f'D1-S{who}', start, stop, .9) for who, start, stop in spans)
    return SpeakerActivity(1, min((s.start for s in spans), default=0.), end or max(s.end for s in spans), end or max(s.end for s in spans), spans)


def talk(r, *spans, until, sounds=None, clock=None, masked=()):
    """Feed all of that in steps of a fifth of a second, and look at every turn as soon as it is due. Returns when that was."""
    looked = []
    for k in range(round(until / .2)):
        lo, hi = .2 * k, .2 * (k + 1)
        r.feed(b'\x01\x00' * 3200, lo, any(a < hi and b > lo for a, b in masked))
        r.observe(activity(*[(w, max(a, lo), min(b, hi)) for w, a, b in spans if a < hi - .01 and b > lo + .01], end=hi))
        if clock is not None:
            clock[0] = hi
        while (turn := r._next()) is not None:
            looked.append((round(hi, 1), turn.speaker, round(turn.seconds, 1)))
            r.accept(turn, turn.seconds, r.generation, sounds(turn) if callable(sounds) else vector() if sounds is None else sounds)
    return looked


def test_profiles_validate_model_numbers_and_unknown_margin():
    g = gallery(True)
    assert g.whose(g.scores(vector()), 1.) == 'Ada' and g.whose(g.scores(vector(1)), 1.) == 'Other'
    assert g.whose(g.scores(vector() + vector(1)), 1.) == ''  # as like one as like the other
    assert g.whose(g.scores(vector(2, other=3)), 1.) == '' and g.whose(g.scores(vector(2, other=3)), 3.) is None  # and after a while that is somebody else
    assert [g.whose({'Ada': like, 'Other': .1}, seconds) for like, seconds in ((.24, 1.), (.3, 1.), (.3, 2.), (.35, 2.))] == ['', 'Ada', '', 'Ada']
    for wrong in (dict(version=1, model_sha256='different', profiles=[]), dict(version=2, model_sha256=MODEL_SHA, profiles=[dict(name='Ada', embeddings=[vector().tolist()] * 3)]),
                  dict(version=1, model_sha256=MODEL_SHA, profiles=[{'name': '\x1b[31m', 'embeddings': [vector().tolist()] * 3}])):
        with pytest.raises(ValueError):
            VoiceGallery(wrong)
    with pytest.raises(ValueError):
        g.scores(np.full(256, np.nan))


def test_somebody_is_known_after_a_second_and_a_short_word_by_the_voice_it_came_in():
    """Hardly anybody speaks for three seconds without a pause, twice in a row, so nobody would be known if that were asked for."""
    now = [0.]
    r = VoiceRecognition(gallery(), clock=lambda: now[0])
    r.reset(1)
    looked = talk(r, (1, .2, 3.), (1, 6., 6.4), (2, 9., 9.4), until=11., sounds=vector(less=.55), clock=now)
    assert looked[0] == (.8, 'D1-S1', .6) and len(looked) == 5  # again at twice as much, and once more when it is over
    assert [(who, name) for who, _, _, name in r.says(11.)] == [('D1-S1', 'Ada'), ('D1-S2', 'Ada')]
    r = VoiceRecognition(gallery(), clock=lambda: now[0])
    r.reset(1)
    talk(r, (1, .2, 3.), (1, 6., 6.3), (2, 9., 9.3), until=11., clock=now)  # too short to be looked at
    assert [(who, name) for who, _, _, name in r.says(11.)] == [('D1-S1', 'Ada'), ('D1-S2', '')]
    assert r.status()['matched_speakers'] == 1 and r.status()['turns'] == 1 and r.status()['lately'][-1]['scores'] == {'Ada': 1.}


def test_a_voice_that_comes_back_can_be_told_before_it_is_looked_at_again():
    """Until its own sound has been looked at it has its name from before, and nobody can say since when. JSON has no word for minus infinity."""
    now = [0.]
    r = VoiceRecognition(gallery(), clock=lambda: now[0])
    r.reset(1)
    talk(r, (1, .2, 3.), (1, 6., 6.3), until=6.6, clock=now)
    told = r.identities(6.6)
    assert [(i.name, i.matched_at) for i in told] == [('Ada', None)]
    json.dumps([asdict(i) for i in told], allow_nan=False)


def test_a_turn_that_sounds_like_nobody_is_not_given_to_whose_voice_the_diarizer_took_it_for():
    now = [0.]
    r = VoiceRecognition(gallery(True), clock=lambda: now[0])
    r.reset(1)
    talk(r, (1, .2, 3.), (1, 6., 9.), until=10., sounds=lambda t: vector() if t.start < 5 else vector(2, other=3), clock=now)
    assert r.owner('D1-S1') == 'Ada' and r.says(10.)[0][3] is None
    r.reset(1)
    talk(r, (1, .2, 3.), (1, 6., 9.), until=10., sounds=lambda t: vector() if t.start < 5 else vector(1), clock=now)
    assert r.says(10.)[0][3] == 'Other' and r.owner('D1-S1') == ''  # and then it is nobody's voice any more


def test_one_short_word_makes_no_voice_of_the_diarizer_s_anybody_s():
    now = [0.]
    r = VoiceRecognition(gallery(), clock=lambda: now[0])
    r.reset(1)
    talk(r, (1, .2, .9), (1, 6., 6.3), until=8., clock=now)
    assert r.named == 1 and r.owner('D1-S1') == '' and r.says(8.)[0][3] == ''


def test_a_name_that_somebody_has_taken_back_is_not_heard_in_their_voice_either():
    now, unsaid = [0.], set()
    r = VoiceRecognition(gallery(), clock=lambda: now[0], hides=lambda name: name.casefold() in unsaid)
    r.reset(1)
    talk(r, (1, .2, 3.), until=4., clock=now)
    assert r.says(4.)[0][3] == 'Ada' and r.identities(4.)
    unsaid.add('ada')
    assert r.says(4.)[0][3] == '' and not r.identities(4.)


def test_what_two_say_at_once_and_what_she_says_is_left_out_and_the_rest_counts():
    now = [0.]
    r = VoiceRecognition(gallery(), clock=lambda: now[0])
    r.reset(1)
    talk(r, (1, 0., 2.), (2, 1., 1.6), until=2., clock=now)
    assert r.turns['D1-S1'].seconds == pytest.approx(1.4, abs=.01) and 'D1-S2' not in r.turns and r.says(2.)[0][3] == 'Ada'
    r.feed(b'\x01\x00' * 3200, 2., True)  # her own voice is silence here, and what was known before it stays
    assert r.says(2.2)[0][3] == 'Ada' and set(r.audio[-1][2]) == {0}


def test_sound_is_bounded_and_a_gap_in_it_is_no_speech():
    r = VoiceRecognition(gallery(), clock=lambda: 6)
    r.reset(1)
    for i in range(100):
        r.feed(b'\x01\x00' * 16000, i, False)
    assert len(r.audio) <= 13 and r.segment(0, 1) is None and r.segment(97, 98) == b'\x01\x00' * 16000
    r.reset(2)
    r.feed(b'\x01\x00' * 16000, 0, False)
    r.feed(b'\x01\x00' * 16000, 2, False)
    assert r.segment(.5, 2.5) is None


def test_names_flow_to_hud_and_revert_without_face_association():
    now = [0.]
    r = VoiceRecognition(gallery(), clock=lambda: now[0])
    r.reset(1)
    talk(r, (1, 0., 2.), until=2.4, clock=now)
    a = replace(activity((1, 1., 2.)), identities=r.identities(2.4))
    aliases = DisplayAliases()
    assert dict(aliases.voice_labels(a)) == {'D1-S1': 'Ada'}
    assert 'Ada' in aliases.voice_context(a)
    assert a.data()['face_association'] == 'unknown'
    assert dict(aliases.voice_labels(replace(a, identities=()))) == {'D1-S1': 'Voice 1'} and not r.identities(17.)


def test_diarization_resets_voice_associations():
    now = [0.]
    r = VoiceRecognition(gallery(), clock=lambda: now[0])
    d = Diarization(ObservationHub(), voice=r, clock=lambda: 6)
    d.sync()
    r.reset(1)
    talk(r, (1, 0., 2.), until=2.4, clock=now)
    assert r.says(2.4)
    d.reset()
    assert r.generation == d.generation and not r.turns and not r.votes
    status = d.status()['voice_recognition']
    assert status['profiles'] == ['Ada'] and status['lately']  # and what the turns before scored is still told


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
    r.observe(activity((1, 0, 3)))
    task = asyncio.create_task(r.run())
    await asyncio.wait_for(entered.wait(), 1)
    r.reset(2)
    release.set()
    await asyncio.sleep(.02)
    assert not r.turns and not r.named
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


def session(folder, *said, hers=()):
    """A recorded session of 40 s, in which (from, until, loudness) somebody speaks and Loopy herself does (from, until)."""
    import json
    import wave
    folder.mkdir(parents=True)
    pcm = np.full(40 * 16000, 5, '<i2')
    for a, b, loud in said:
        pcm[round(a * 16000):round(b * 16000)] = loud
    with wave.open(str(folder / 'mic_16k.wav'), 'wb') as w:
        w.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        w.writeframes(pcm.tobytes())
    (folder / 'mic_16k.jsonl').write_text('\n'.join(json.dumps(dict(captured_at=500 + i * .02, offset=i * 320, samples=320)) for i in range(2000)))
    (folder / 'app_events.jsonl').write_text(json.dumps(dict(t_ms=500_000)) + '\n')
    (folder / 'speaker.jsonl').write_text('\n'.join(json.dumps(dict(t=500 + a - .4, lead_s=.4, samples=round((b - a) * 16000), rate=16000, peak=.3)) for a, b in hers))
    return str(folder)


def test_a_profile_comes_from_the_seconds_in_which_only_they_speak_and_needs_their_yes(tmp_path, monkeypatch, capsys):
    import sys
    from types import SimpleNamespace

    from tools.dev import voices

    def embed(pcm):  # everybody has a loudness of their own
        loud = np.frombuffer(pcm, '<i2')
        middle = float(np.median(loud))
        return None if middle < 50 else vector({100: 0, 200: 1}.get(middle, 3), less=.1 * float(np.mean(loud != middle)))
    monkeypatch.setitem(sys.modules, 'loopy_voice_worker', SimpleNamespace(Encoder=lambda model: SimpleNamespace(embed=embed)))
    rec, path = session(tmp_path / 'a' / 'rec', (0, 20, 100), (8, 12, 300), (20, 36, 200), hers=((8, 11.4),)), tmp_path / 'voices' / 'voices.json'

    def do(*args):
        return voices.main(['--gallery', str(path), *args])
    assert 'who said yes' in do('enrol', 'Ada', '--consent', 'yes', f'{rec}@0-20') and 'in which seconds' in do('enrol', 'Ada', '--consent', 'she said yes, 1 May 2026', rec)
    assert do('enrol', 'Ada', '--consent', 'she said yes, 1 May 2026', f'{rec}@0-9,11-20') == 0 and 'Ada: 8 times 2 s' in capsys.readouterr().out
    assert 'too much like Ada' in do('enrol', 'Bea', '--consent', 'she said yes, 1 May 2026', f'{rec}@0-20')
    assert 'Only' in do('enrol', 'Bea', '--consent', 'she said yes, 1 May 2026', f'{rec}@20-26')
    assert do('enrol', 'Bea', '--consent', 'she said yes, 1 May 2026', f'{rec}@20-36') == 0
    g = VoiceGallery.load(path)
    assert g.whose(g.scores(vector()), 1.) == 'Ada' and g.whose(g.scores(vector(1)), 1.) == 'Bea' and path.stat().st_mode & 0o77 == 0
    assert do('remove', 'Ada') == 0 and list(VoiceGallery.load(path).profiles) == ['Bea'] and 'called Ada' in do('remove', 'Ada')
    assert do('remove', 'Bea') == 0 and not path.exists()


def test_a_gallery_that_cannot_be_read_gives_way_to_the_older_one_and_never_keeps_her_asleep(tmp_path, monkeypatch, caplog):
    import json
    from types import SimpleNamespace

    from loopy.perception import voice
    from loopy.runtime.app import own_voices

    def file(name, *people):
        rows = [dict(name=n, consent='yes, 1 May 2026', embeddings=[vector(i).tolist()] * 3) for i, n in enumerate(people)]
        (path := tmp_path / name).write_text(json.dumps(dict(version=2, model_sha256=MODEL_SHA, profiles=rows)))
        return path
    own, older = file('voices.json', 'Ada', 'Bea'), file('older.json', 'Ada')
    monkeypatch.setattr(voice, 'place', lambda: own)
    args = SimpleNamespace(mode='network', voice_gallery=older)
    assert list(own_voices(args).profiles) == ['Ada', 'Bea']
    assert list(own_voices(SimpleNamespace(mode='network', voice_gallery=None)).profiles) == ['Ada', 'Bea']  # no setting has to name it
    assert list(own_voices(SimpleNamespace(mode='simulator', voice_gallery=older)).profiles) == ['Ada']
    own.write_text('{')
    assert list(own_voices(args).profiles) == ['Ada'] and 'cannot be read' in caplog.text
    older.unlink()
    assert own_voices(args) is None
