from types import SimpleNamespace

import numpy as np
import pytest

from loopy.perception.stub_voice import StubVoice, motion_request


@pytest.mark.parametrize("text,purpose", [
    ("Loopy, could you tilt your head to your right and hold it?", "request"),
    ("Please nod your head.", "request"), ("Look left.", "request"),
    ("Can you wave to me?", "request"), ("I saw someone wave to me.", None),
    ("Resume tracking.", "release"), ("Hold still.", "request"),
    ("I saw her nod.", None), ("Don't look left.", None), ("Nod if you agree.", None),
    ("He said 'look right'.", None), ("Looks like rain.", None),
])
def test_spoken_commands_and_background_conversation(text, purpose):
    request = motion_request(text)
    assert (request and request["purpose"]) == purpose


def test_canonical_mic_segments_once_and_discards_speaker_echo_and_sequence_gaps():
    host = SimpleNamespace(audio=SimpleNamespace(speaker_voiced=False),
                           runtime=SimpleNamespace(snapshot=SimpleNamespace(scope=1), is_current=lambda s: s == 1),
                           outputs=SimpleNamespace(motion_ready=True), body_policy=SimpleNamespace(directive_token="request"))
    voice = StubVoice(host)
    voice.ready = True
    def feed(i, amplitude):
        voice.offer(SimpleNamespace(pcm=np.full(320, amplitude, dtype="<i2").tobytes(), sequence=i, captured_at=i/50))
    for i in range(36):
        feed(i, 2000 if 4 <= i < 22 else 0)
    scope, token, at, seq, audio = voice.queue.get_nowait()
    assert (scope, token, at, seq) == (1, "request", 33/50, 33)
    assert len(audio) == 34*640
    for i in range(40, 45):
        feed(i, 2000)
    for i in range(47, 70):
        feed(i, 2000 if i < 52 else 0)
    host.audio.speaker_voiced = True
    for i in range(70, 105):
        feed(i, 2000 if i < 89 else 0)
    assert voice.queue.empty()
