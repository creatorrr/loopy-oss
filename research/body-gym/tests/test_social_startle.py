from types import SimpleNamespace

import numpy as np
import pytest
from body_gym.conversation_contract import AXES
from body_gym.social_startle import EARS, HEADING, TemporalImpact, demonstrated_offsets
from body_gym.style_bank import origin


def sample(kind, observation):
    assert observation["sound_direction"] == (0, 0, 0, 0)
    start = np.zeros(len(AXES))
    end = start.copy()
    if kind == "startle":
        end[AXES.index("forward_mm")] = -0.18
        end[AXES.index("roll_deg")] = 0.18
        end[HEADING] = 0.20
    else:
        end[EARS] = [0.20, -0.20]
    return dict(origin=start, action=dict(count=1, axes=[end != 0], target=[end]))


def test_startle_uses_measured_origin_and_returns_to_speaker():
    detector = TemporalImpact.__new__(TemporalImpact)
    detector.antenna_beat = True
    detector.detected = lambda audio: True
    obs = dict(sound_direction=[1, 1, -.35, .1], audio=[], state=[1, -2, 12, 4, -12, 10, 0, 0, 0],
               modes=[0, .85, .5], remaining=[0.0])
    plan = detector.response(SimpleNamespace(sample=sample), obs)
    assert plan["count"] == 2
    assert not plan["axes"][:, HEADING].any()
    assert plan["axes"][0, EARS].all()
    path = demonstrated_offsets(dict(origin=origin(obs["state"]), action=plan))
    assert abs(path[0]).max() > 0.15
    np.testing.assert_allclose(path[-1], 0, atol=1e-6)


@pytest.mark.parametrize("override", [
    {"playback_turn": "own"}, {"playback_words_tail": True}, {"remaining": [.3]},
    {"sound_direction": [1, 1, .2, 1.1]}, {"sound_direction": [1, 0, .2, 0]},
    {"system2_directed": True, "system2_first_observation": True},
])
def test_impact_abstains_before_audio_or_motor_inference(override):
    detector = TemporalImpact.__new__(TemporalImpact)
    obs = dict(sound_direction=[1, 1, .2, 0], remaining=[0.0])
    assert detector.response(None, obs | override) is None


def test_fresh_speaker_turn_restores_unowned_axes(monkeypatch):
    from body_gym import speaker_attention
    from body_gym.actions import empty_action

    detector = TemporalImpact.__new__(TemporalImpact)
    detector.follow_speaker = True
    old = empty_action(9)
    old["count"] = 2
    roll, yaw = AXES.index("roll_deg"), AXES.index("yaw_deg")
    old["axes"][1, [roll, *EARS]] = 1
    old["target"][1, [roll, *EARS]] = [-.12, -.15, .11]
    move = empty_action(9)
    move["count"] = 1
    move["axes"][0, [yaw, EARS[0]]] = 1
    move["target"][0, [yaw, EARS[0]]] = [.14, .09]
    move["seconds"][0, 0] = .44
    monkeypatch.setattr(speaker_attention, "attend", lambda bank, obs: move)
    obs = dict(remaining=[.3], state=[0.] * 9, plan=old, sound_direction=[1, 1, .4, 0], room_impact_owned=True)
    result = detector.response(None, obs)
    assert result["count"] == 1
    np.testing.assert_allclose(result["target"][0, [yaw, roll, *EARS]], [.14, -.12, .09, .11])
    assert old["axes"][1, [roll, *EARS]].all()


def test_new_room_impact_interrupts_visual_attention_without_a_speaker_bearing():
    detector = TemporalImpact.__new__(TemporalImpact)
    detector.antenna_beat = True
    windows = []
    detector.detected = lambda audio, *, window: windows.append(window) or True
    bank = SimpleNamespace(sample=sample)
    obs = dict(remaining=[.4], room_onset_age=.34, modes=[0, .8, .6], audio=[], issued=[1.], time=[2.],
               state=[0.] * 9, tracking_face=True, sound_direction=[0, 0, 0, 0])
    assert detector.response(bank, obs)["count"] == 2
    assert windows == pytest.approx([.46])
    assert detector.response(bank, obs | {"system2_directed": True}) is None
    assert detector.response(bank, obs | {"room_onset_age": .8}) is None
