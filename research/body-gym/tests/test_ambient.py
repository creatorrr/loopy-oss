from types import SimpleNamespace

import numpy as np
from body_gym.actions import empty_action
from body_gym.ambient import BODY, YAW, quiet_action
from body_gym.quiet_scan import ScanTiming
from body_gym.speaker_attention import attend, recover_turn
from body_gym.style_bank import LIMIT, origin
from body_gym.waypoint_timing import rehearses


def test_missing_coverage_and_modes_yield_to_the_backbone():
    for obs in ({}, {"modes": [0, 0.3, 0.7]}, {"coverage": [1] * 5}):
        assert quiet_action(None, obs) is None
        assert ScanTiming([], resting=True).due(obs) is None


def test_listening_requires_fresh_voiced_bearing_and_available_head():
    bank = SimpleNamespace(listening={"deadband_deg": 7})
    for direction, remaining in [
        ([0, 1, 0.55, 0], 0),
        ([1, 0, 0.55, 0], 0),
        ([1, 1, 0.55, 1.2], 0),
        ([1, 1, 0.55, 0], 0.5),
        ([1, 1, np.sin(np.deg2rad(5)), 0], 0),
    ]:
        assert (
            attend(bank, {"remaining": [remaining], "sound_direction": direction})
            is None
        )


def test_calibrated_listening_maintains_alignment_and_yields_to_a_fresh_request():
    bank = SimpleNamespace(listening={"deadband_deg": 7, "maintain_aligned_gaze": True})
    obs = dict(remaining=[0], sound_direction=[1, 1, 0.05, 0])
    assert attend(bank, obs)["count"] == 0
    assert (
        attend(bank, dict(obs, system2_directed=True, time=[12], issued=[12])) is None
    )
    assert attend(bank, dict(obs, sound_direction=[1, 0, 0.05, 0])) is None


def test_calibrated_listening_shares_a_turn_according_to_head_lead_and_speaker_side():
    sample = empty_action(9)
    sample["count"] = 1
    sample["axes"][0, [YAW, BODY]] = 1
    sample["target"][0, [YAW, BODY]] = 0.3
    sample["seconds"][0, 0] = 1
    bank = SimpleNamespace(
        listening=dict(
            deadband_deg=7,
            torso_fraction=0.65,
            torso_assist=dict(edges_deg=[-4, 4], fractions=[0.65, 1, 1.2]),
        ),
        sample=lambda *args: dict(action=sample, origin=np.zeros(9)),
    )
    state = [0, 0, 10, 4, 0, 0, 0, 0, 0]
    for side, expected in [(1, 1.2), (-1, 0.65)]:
        action = attend(
            bank, dict(state=state, remaining=[0], sound_direction=[1, 1, side, 0])
        )
        travel = (action["target"][0] - origin(state)) * LIMIT
        assert np.isclose(travel[BODY], expected * travel[YAW])
        assert np.sign(travel[YAW]) == side


def test_listening_turn_can_leave_a_bowed_pose_with_the_same_heading_and_ear_target():
    state = [-2.4, 10.4, 0, 0, -55.35, 56.5, -0.00262, 0, -0.00404]
    original = empty_action(9)
    original["count"] = 1
    original["axes"][0, [YAW, BODY, 5]] = 1
    original["target"][0, [YAW, BODY, 5]] = [-0.48, -0.64, -0.219]
    original["seconds"][0] = [1.2, 0.12]
    assert not rehearses(original, state)
    recovery = dict(neck_fraction=0.0, height_mm=3.0, turn_lead=0.38)
    candidate = recover_turn(original, state, recovery)
    assert candidate is not None and rehearses(candidate, state)
    np.testing.assert_allclose(
        candidate["target"][1, [YAW, BODY, 5]], original["target"][0, [YAW, BODY, 5]]
    )
    assert candidate["seconds"].sum() <= 2


def test_tracked_face_suspends_scheduled_scans_and_a_local_tilt_yields_to_a_request():
    import pytest
    from body_gym.conversation_contract import IDLE
    from body_gym.expressive_policy import realize

    class BackboneReached(Exception):
        pass

    def features(*_):
        raise BackboneReached

    move = empty_action(9)
    move["count"] = 1
    bank = SimpleNamespace(language=None, listening=None, room_sound=None, visual_interest=None,
                           ambient=False, groups={}, scan_timing=SimpleNamespace(due=lambda o: "quiet-positive"),
                           request=lambda text: "release" if text == IDLE else "turn",
                           directed_action=lambda kind, obs: move if kind == "turn" else None,
                           action=lambda kind, obs: move)
    policy = SimpleNamespace(style_bank=bank, trajectory_policy=None, command_memory=None,
                             device="cpu", conversation_features=features)
    obs = dict(instruction=IDLE, remaining=[0.], affect="calm", system2_directed=False)
    assert realize(policy, [obs])[0].argmax().item() == 1
    assert realize(policy, [obs | {"tracking_face": True}])[0].argmax().item() == 0
    with pytest.raises(BackboneReached):
        realize(policy, [obs | {"tracking_face": True, "new_tracker_update": True}])
    tilting = obs | {"tracking_face": True, "mirroring_face_tilt": True}
    assert realize(policy, [tilting])[0].argmax().item() == 0
    high = obs | {"reacquiring_upper_face": True}
    assert realize(policy, [high])[0].argmax().item() == 0
    assert realize(policy, [high | {"system2_directed": True, "instruction": "Look toward the door."}])[0].argmax().item() == 1
    waving = obs | {"wave_plan_owner": "hand_wave", "remaining": [.5]}
    assert realize(policy, [waving])[0].argmax().item() == 0
    assert realize(policy, [waving | {"system2_directed": True, "instruction": "Look toward the door."}])[0].argmax().item() == 1
    directed = tilting | {"system2_directed": True, "instruction": "Look toward the door."}
    assert realize(policy, [directed])[0].argmax().item() == 1


def test_face_and_array_share_the_same_speaker_but_leave_a_second_bearing_available():
    bank = SimpleNamespace(listening={"deadband_deg": 7})
    obs = dict(remaining=[0.], sound_direction=[1, 1, np.sin(np.deg2rad(21)), 0.], tracked_face_error_deg=16.)
    assert attend(bank, obs)["count"] == 0
