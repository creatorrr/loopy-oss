from dataclasses import astuple

import numpy as np
import pytest
from body_gym import curiosity_movement
from body_gym.curiosity_movement import CuriosityMovement
from body_gym.style_bank import origin

from loopy.motion.body import Pose


@pytest.mark.parametrize("weights", [np.zeros((43, 29)), np.full((43, 30), np.nan)])
def test_rejects_invalid_curiosity_checkpoint(tmp_path, weights):
    path = tmp_path / "curiosity-movement.npz"
    np.savez(path, weights=weights)
    with pytest.raises(ValueError, match="invalid exploratory movement weights"):
        CuriosityMovement(path)


def test_exploration_scales_relative_targets_and_yields_on_rehearsal_failure(
    tmp_path, monkeypatch
):
    weights = np.zeros((43, 30))
    weights[3, [2, 12, 22]] = [0.12, -0.1, 0.04]
    weights[0, [9, 19, 29]] = 0.4
    path = tmp_path / "curiosity-movement.npz"
    np.savez(path, weights=weights)
    model = CuriosityMovement(path)
    state = astuple(Pose(roll=2))
    quiet, active = [
        model.action({"state": state, "modes": [0.1, 0.5, drive]}, 8)
        for drive in (0.0, 1.0)
    ]
    assert quiet["count"] == active["count"] == 3
    np.testing.assert_allclose(quiet["target"][:3, 2], origin(state)[2])
    np.testing.assert_allclose(
        active["target"][:3, 2] - quiet["target"][:3, 2],
        [0.12, -0.1, 0.04],
        atol=1e-5,
    )
    monkeypatch.setattr(curiosity_movement, "rehearses", lambda *args: False)
    assert model.action({"state": state, "modes": [0.1, 0.5, 1.0]}, 8) is None
