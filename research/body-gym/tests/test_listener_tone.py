from types import SimpleNamespace

import numpy as np
import pytest
from body_gym.listener_tone import ListenerTone, paused_speech


def syllables():
    wave = np.zeros(32000, dtype=np.float32)
    wave[6400:24000] = .12 * np.sin(np.arange(17600) * .13)
    return wave


def test_short_pause_keeps_observed_speech_and_aligns_its_end():
    wave = syllables()
    aligned = paused_speech(wave)
    np.testing.assert_array_equal(aligned[11200:28800], wave[6400:24000])
    assert np.count_nonzero(aligned[:11200]) == np.count_nonzero(aligned[28800:]) == 0
    assert paused_speech(np.zeros_like(wave)) is None
    assert paused_speech(np.roll(wave, -640)) is None  # more than 500 ms since speech
    assert paused_speech(np.roll(wave, 7680)) is None  # only 20 ms since speech


@pytest.mark.parametrize("overrides", [
    {"recent_speaker": [1, 1, .6, .4]}, {"recent_speaker": [1, 1, 0, 1.01]},
    {"recent_speaker": [0, 0, 0, 0]}, {"playback_turn": "loopy"},
    {"playback_words_tail": True}, {"playback_cut_age": .3},
    {"system2_directed": True, "system2_first_observation": True},
    {"remaining": [.8]}, {"listener_tone_age": 1.8},
])
def test_listening_priority_guards_precede_classification(overrides):
    obs = dict(sound_direction=[1, 0, 0, 0], recent_speaker=[1, 1, 0, .4], remaining=[0])
    bank = SimpleNamespace(listening={"deadband_deg": 8})
    detector = ListenerTone.__new__(ListenerTone)
    assert detector.response(bank, obs | overrides) is None


def test_classifier_calibration_preserves_class_order_and_rejects_nonfinite(monkeypatch):
    import torch

    detector = ListenerTone.__new__(ListenerTone)
    detector.mix = .5
    detector.model = lambda _: torch.tensor([[0., 1., -2.]])
    detector.expert = SimpleNamespace(run=lambda *_: [np.full((1, 9), 1 / 9)])
    detector.coef = np.zeros((3, 9))
    detector.mean, detector.scale = np.zeros(9), np.ones(9)
    detector.bias = np.array([0., -2., 5.])
    wave = syllables()
    expected = np.exp([0., -.5, 1.5])
    np.testing.assert_allclose(detector.probabilities(wave), expected / expected.sum())
    monkeypatch.setattr(detector, "probabilities", lambda wave: np.array([0., np.nan, .98]))
    detector.minimum_frames = 4
    bank = SimpleNamespace(listening={"deadband_deg": 8})
    obs = dict(sound_direction=[1, 1, 0, 0], remaining=[0.], audio=wave)
    assert detector.response(bank, obs) is None


def test_single_response_trial_abstains_on_warmth_before_requesting_motion():
    detector = ListenerTone.__new__(ListenerTone)
    detector.minimum_frames = 4
    detector.cutoff = [0., .74, .78]
    detector.respond_to = frozenset({"downcast"})
    detector.probabilities = lambda wave: np.array([.01, .98, .01])
    obs = dict(sound_direction=[1, 1, 0, 0], remaining=[0.], audio=syllables())
    assert detector.response(SimpleNamespace(listening={"deadband_deg": 8}), obs) is None


def test_same_delivery_is_consumed_only_for_the_current_listening_turn():
    detector = ListenerTone.__new__(ListenerTone)
    detector.minimum_frames = 4
    detector.cutoff = [0., .74, .78]
    detector.respond_to = {"warm", "downcast"}
    detector.probabilities = lambda _: np.array([.01, .01, .98])
    obs = dict(sound_direction=[1, 1, 0, 0], remaining=[0.], audio=syllables(),
               listener_acknowledged=["downcast"])
    bank = SimpleNamespace(listening={"deadband_deg": 8})
    assert detector.response(bank, obs) is None


def test_streaming_crops_use_only_current_speaker_audio():
    from body_gym.listener_prefix import speech_prefixes

    wave = np.linspace(.05, .9, 32000, dtype=np.float32)
    assert speech_prefixes(wave, .50) is None
    assert speech_prefixes(wave, np.nan) is None
    assert speech_prefixes(np.zeros_like(wave), 2.) is None
    crops = speech_prefixes(wave, 1.)
    for crop, end in zip(crops, (28160, 32000), strict=True):
        samples = end - 16000
        np.testing.assert_array_equal(crop[28800-samples:28800], wave[16000:end])
        assert not crop[:28800-samples].any()
        assert not crop[28800:].any()


def test_streaming_tone_requires_both_prefixes_to_agree():
    import torch
    from body_gym.listener_prefix import PrefixTone

    reader = PrefixTone.__new__(PrefixTone)
    reader.thresholds = np.array([.80, .75])
    wave = np.full(32000, .15, dtype=np.float32)
    reader.model = lambda _: torch.tensor([[0., 4., 0.], [0., 4., 0.]])
    assert reader.classify(wave, 2.) == 1
    reader.model = lambda _: torch.tensor([[0., 4., 0.], [0., 0., 4.]])
    assert reader.classify(wave, 2.) == 0
    reader.model = lambda _: torch.tensor([[0., 1., 0.], [0., 4., 0.]])
    assert reader.classify(wave, 2.) == 0
    reader.thresholds = np.array([[.99, .99], [.95, .95], [.80, .80]])
    reader.model = lambda _: torch.tensor([[0., 3., 0.], [0., 3., 0.]])
    assert reader.classify(wave, 2., .2) == 0
    assert reader.classify(wave, 2., 1.) == 1
    assert reader.classify(wave, 2., np.nan) == 0


def test_general_body_inference_resumes_after_the_listening_window():
    from body_gym.conversation_contract import IDLE
    from body_gym.expressive_policy import realize

    class FullInference(Exception):
        pass

    def fallback(*args):
        raise FullInference

    bank = SimpleNamespace(
        request=lambda _: "release", listening={}, language=None, social_startle=None,
        listener_tone=SimpleNamespace(attention_window=1.4, response=lambda *_: None),
        room_sound=None, visual_interest=None, scan_timing=None, directed_action=lambda *_: None,
    )
    policy = SimpleNamespace(
        style_bank=bank, device="cpu", trajectory_policy=None, command_memory=None,
        conversation_features=fallback,
    )
    obs = dict(instruction=IDLE, remaining=[.2], listener_voice_age=.6)
    counts, *_ = realize(policy, [obs])
    assert counts.argmax().item() == 0
    for change in ({"listener_voice_age": 1.5}, {"instruction": "Look at the door."}):
        with pytest.raises(FullInference):
            realize(policy, [obs | change])
    policy.config = {"wait_for_camera_history": True}
    single = obs | dict(listener_voice_age=2., exposure=[-1., 5.], audio=np.zeros(320),
                        time=[5.], issued=[3.])
    assert realize(policy, [single])[0].argmax().item() == 0
    for change in ({"exposure": [5., 5.25]}, {"audio": np.ones(320)}, {"system2_directed": True}):
        with pytest.raises(FullInference):
            realize(policy, [single | change])


def test_listener_decoder_keeps_the_speaker_heading_and_the_learned_end_pose(tmp_path):
    from body_gym.conversation_contract import AXES
    from body_gym.listener_pleasure import ListenerPleasure

    weights = np.zeros((86, 44), np.float32)
    mask = np.zeros(9, bool)
    roll = AXES.index("roll_deg")
    mask[roll] = True
    for i in range(4):
        weights[43, i * 11 + roll] = [.05, .19, .07, .14][i]
        weights[43, i * 11 + 9] = .32
    filename = tmp_path / "listener-pleasure.npz"
    np.savez(filename, weights=weights, mask=mask)
    decoder = ListenerPleasure(filename)
    obs = dict(state=[0.] * 9, modes=[0., .8, .4])
    plan = decoder.action(8, obs)
    assert plan["count"] == 4
    assert plan["target"][-1, roll] == pytest.approx(.14)
    assert not plan["axes"][:, AXES.index("yaw_deg")].any()
    assert decoder.action(8, {**obs, "modes": [np.nan, .8, .4]}) is None
    mask[AXES.index("yaw_deg")] = True
    np.savez(filename, weights=weights, mask=mask)
    with pytest.raises(ValueError, match="Invalid listener pleasure decoder"):
        ListenerPleasure(filename)
