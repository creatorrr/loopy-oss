"""A single, interruptible exploratory look learned from rehearsed waypoint targets."""

import numpy as np

from loopy.motion.body import Pose

from .actions import empty_action
from .style_bank import origin
from .waypoint_timing import rehearses, retime


def features(pose, modes, style):
    valence, arousal, exploration = modes
    character = np.eye(10)[style]
    return np.r_[
        1.0,
        valence,
        arousal,
        exploration,
        arousal * exploration,
        character,
        character * exploration,
        pose,
        pose * exploration,
    ]


class CuriosityMovement:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as model:
            self.weights = model["weights"]
        if self.weights.shape != (43, 30) or not np.isfinite(self.weights).all():
            raise ValueError("invalid exploratory movement weights")

    def action(self, observation, style):
        state = observation["state"]
        pose = origin(state)
        x = features(pose, observation["modes"], style)
        prediction = np.einsum("i,ij->j", x, self.weights).reshape(3, 10)
        if not np.isfinite(prediction).all():
            return None
        for scale in (1.0, 0.8, 0.6, 0.4):
            action = empty_action(9)
            action["count"] = 3
            action["axes"][:3] = 1
            action["target"][:3] = np.clip(pose + scale * prediction[:, :9], -1, 1)
            action["seconds"][:3, 0] = np.clip(
                np.rint(25 * prediction[:, 9]) / 25, 0.16, 0.80
            )
            action = retime(action, Pose(*state), 1.0)
            if action is not None and rehearses(action, state):
                return action
        return None
