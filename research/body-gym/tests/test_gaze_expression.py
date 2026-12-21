from dataclasses import astuple

import numpy as np
import pytest
from body_gym import gaze_expression
from body_gym.actions import empty_action
from body_gym.conversation_contract import IDLE
from body_gym.gaze_expression import ANGLE_SCALE, CHANNELS, GazeExpression, face_target
from body_gym.style_bank import LIMIT


@pytest.mark.parametrize("left", [True, False])
def test_expression_reflects_ears_and_preserves_gaze_and_duration(
    tmp_path, monkeypatch, left
):
    pattern = np.array([[2, -13, 24], [8, -9, 41], [6, -12, 32]])
    weights = np.zeros((33, 9))
    weights[0] = (pattern / ANGLE_SCALE).ravel()
    path = tmp_path / "gaze-expression.npz"
    np.savez(path, weights=weights)
    model = GazeExpression(path)
    base = empty_action(9)
    base["count"] = 3
    base["axes"][:3] = 1
    base["target"][:3] = 0.1
    base["seconds"][:3, 0] = [0.34, 0.38, 0.26]
    monkeypatch.setattr(gaze_expression, "rehearses", lambda plan, state: True)
    obs = {"state": np.zeros(9), "modes": [0.2, 0.5, 0.9]}
    result = model.apply(base, obs, left, 8)
    expected = pattern if left else -pattern[:, [0, 2, 1]]
    assert np.allclose(result["target"][:3, CHANNELS] * LIMIT[CHANNELS], expected)
    other = [i for i in range(9) if i not in CHANNELS]
    assert np.array_equal(base["target"][:, other], result["target"][:, other])
    assert np.array_equal(base["seconds"], result["seconds"])
    assert np.allclose(base["target"][:3], 0.1)
    assert np.allclose(face_target(expected, left), pattern)
    monkeypatch.setattr(gaze_expression, "rehearses", lambda plan, state: False)
    assert model.apply(base, obs, left, 8) is base
    assert model.apply(base, obs, left, None) is base


def test_glance_allows_a_new_sighting_speech_or_instruction_during_dwell():
    model = GazeExpression.__new__(GazeExpression)
    model.dwell = 1.0
    action = empty_action(9)
    action["count"] = 1
    quiet = dict(
        visual_settled_for=0.25,
        instruction=IDLE,
        audio=np.zeros(10),
        own_audio=np.zeros(10),
        state=np.zeros(9),
    )
    assert model.resume_scan(action, quiet)["count"] == 0
    for update in (
        {"instruction": "Hold your head still."},
        {"playback_turn": "reply"},
        {"sound_direction": [20, 1]},
        {"audio": np.ones(10)},
        {"own_audio": np.ones(10)},
        {"visual_settled_for": None},
    ):
        assert model.resume_scan(action, quiet | update) is action
    new_look = dict(action, visual_exposure=12.0)
    assert model.resume_scan(new_look, quiet) is new_look


def test_return_scan_can_complete_after_dwell_from_a_turned_posture():
    from body_gym.waypoint_timing import rehearses

    from loopy.motion.body import Pose

    model = GazeExpression.__new__(GazeExpression)
    model.dwell = 1.0
    action = empty_action(9)
    action["count"] = 1
    action["axes"][0, [0, 3]] = 1
    action["target"][0, [0, 3]] = [0.25, 0.22]
    action["seconds"][0] = [0.32, 0.12]
    state = astuple(Pose(yaw=-10, body=-9, z=0.001))
    observation = dict(
        visual_settled_for=1.2,
        instruction=IDLE,
        audio=np.zeros(10),
        own_audio=np.zeros(10),
        state=state,
    )
    assert not rehearses(action, state)
    result = model.resume_scan(action, observation)
    assert result["count"] == 1 and result["seconds"][0][0] > action["seconds"][0][0]
    assert np.allclose(result["target"], action["target"])
    assert rehearses(result, state)


def test_learned_peek_points_along_gaze_and_can_yield_to_clearance(
    tmp_path, monkeypatch
):
    from body_gym.gaze_expression import POSITION, YAW

    path = tmp_path / "gaze-expression.npz"
    movement = np.zeros((33, 6))
    movement[0] = [2, 0, 8, 2, 6, 1]
    np.savez(path, weights=np.zeros((33, 9)), approach_weights=movement)
    model = GazeExpression(path)
    plan = empty_action(9)
    plan["count"] = 3
    plan["axes"][:3] = 1
    plan["target"][:3, YAW] = -30 / LIMIT[YAW]
    plan["seconds"][:3, 0] = [0.36, 0.40, 0.28]
    obs = dict(state=np.zeros(9), modes=[0, 0.5, 0.9])
    monkeypatch.setattr(gaze_expression, "rehearses", lambda plan, state: True)
    result = model.apply(plan, obs, False, 2)
    expected = np.column_stack(
        (np.cos(np.pi / 6) * np.array([2, 8, 6]), [-1, -4, -3], [1, 3, 2])
    )
    assert np.allclose(result["target"][:3, POSITION] * LIMIT[POSITION], expected)
    assert np.array_equal(result["target"][:, YAW], plan["target"][:, YAW])
    assert np.array_equal(result["seconds"], plan["seconds"])
    assert np.allclose(model.apply(result, obs, False, 2)["target"], result["target"])
    assert np.allclose(
        model.apply(plan, dict(obs, modes=[0, 0.5, 0]), False, 2)["target"],
        plan["target"],
    )
    monkeypatch.setattr(
        gaze_expression,
        "rehearses",
        lambda action, state: not action["target"][:, POSITION].any(),
    )
    assert np.allclose(model.apply(plan, obs, False, 2)["target"], plan["target"])


def test_posture_can_lift_and_reconsider_before_settling(tmp_path):
    from body_gym.conversation_contract import AXES
    from body_gym.gaze_expression import POSITION
    from body_gym.waypoint_timing import rehearses

    movement = np.zeros((33, 12))
    movement[0] = [-4, 0, -1, -0.25, 2, 4, -2, -0.25, 1, 3, -1, -0.25]
    expression = np.zeros((33, 9))
    expression[0, ::3] = 4 / ANGLE_SCALE[0]
    path = tmp_path / "gaze-expression.npz"
    np.savez(path, weights=expression, approach_weights=movement)
    model = GazeExpression(path)
    action = empty_action(9)
    action["count"] = 3
    action["axes"][:3] = 1
    action["seconds"][:3, 0] = [0.36, 0.48, 0.28]
    state = np.zeros(9)
    result = model.apply(action, dict(state=state, modes=[0, 0.5, 0.9]), True, 7)
    mm = result["target"][:3, POSITION] * LIMIT[POSITION]
    assert np.allclose(mm, [[-4, 0, 1], [2, 0, 5], [1, 0, 4]])
    pitch, roll = [AXES.index(name) for name in ("pitch_deg", "roll_deg")]
    assert np.allclose(result["target"][:3, pitch] * LIMIT[pitch], [-1, -2, -1])
    assert np.allclose(result["target"][:3, roll] * LIMIT[roll], 3)
    assert rehearses(result, state)
