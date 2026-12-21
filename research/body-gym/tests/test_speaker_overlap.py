from types import SimpleNamespace

import numpy as np

from body_gym.playback_words import PlaybackWords
from body_gym.speaker_overlap import SpeakerOverlap, overlap_features


def test_overlapping_voice_and_delayed_playback(tmp_path):
    rng = np.random.default_rng(610)
    own = rng.normal(0, 0.05, 32000).astype("f")
    echo = np.r_[np.zeros(2400), -0.3 * own[:-2400]]
    other = rng.normal(0, 0.05, 32000).astype("f")
    assert overlap_features(echo, own)[1] > 0.99
    assert overlap_features(other + echo, own)[1] < 0.50
    model = tmp_path / "speaker-overlap.npz"
    np.savez(model, weights=[0, -1, 0, 0, 0, 0, 0], bias=0.7)
    cue = SpeakerOverlap(model)
    obs = dict(audio=echo, own_audio=own, sound_direction=[1, 1, .6, 0])
    assert not cue.present(obs)
    assert cue.present(dict(obs, audio=other + echo))
    assert not cue.present(dict(obs, audio=other, sound_direction=[1, 0, .6, 0]))
    assert not cue.present(dict(obs, audio=other, sound_direction=[1, 1, .6, 1.1]))


def test_new_room_speaker_can_interrupt_a_later_marked_clause(monkeypatch):
    from body_gym import speaker_attention

    gesture = {"count": 2}
    monkeypatch.setattr(speaker_attention, "attend", lambda bank, obs: gesture)
    bank = SimpleNamespace(request=lambda text: text, speaker_overlap=SimpleNamespace(present=lambda o: True))
    policy = SimpleNamespace(style_bank=bank)
    words = PlaybackWords.__new__(PlaybackWords)
    words.audio = None
    obs = dict(instruction="release", playback_turn="reply", playback_phrase=13, playback_words="And another thing.",
               playback_gesture_done=True, own_audio=np.full(32000, .1), remaining=[0.])
    assert words.action(policy, obs) is gesture
    assert words.action(policy, dict(obs, instruction="hold")) is None
    bank.speaker_overlap.present = lambda o: False
    assert words.action(policy, obs)["count"] == 0
