"""Replay a fitted acknowledgement relative to the pose facing the speaker."""

import numpy as np

from loopy.motion.body import Pose

from .actions import empty_action
from .conversation_contract import AXES
from .speech_motor import celebration_features
from .style_bank import origin
from .waypoint_timing import fit_packet_time, rehearses, retime


class ListenerPleasure:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.weights = data["weights"]
            self.mask = data["mask"]
            self.fit_packet = bool(data["fit_packet"]) if "fit_packet" in data else False
        if (
            self.weights.shape != (86, 44)
            or self.weights.dtype.kind != "f"
            or not np.isfinite(self.weights).all()
            or self.mask.shape != (9,)
            or self.mask.dtype != bool
            or self.mask[AXES.index("yaw_deg")]
            or not self.mask.any()
        ):
            raise ValueError("Invalid listener pleasure decoder")

    def action(self, style, observation):
        if style is None:
            return None
        state = observation["state"]
        pose = origin(state)
        features = celebration_features(style, observation["modes"], pose)
        if not np.isfinite(features).all():
            return None
        rows = np.einsum("i,ij->j", features, self.weights).reshape(4, 11)
        if not np.isfinite(rows).all():
            return None
        travel = np.clip(np.rint(rows[:, 9] * 25) / 25, .16, 1.5)
        holds = np.clip(np.rint(rows[:, 10] * 25) / 25, 0, .20)
        action = empty_action(9)
        action["count"] = 4
        action["axes"][:] = self.mask
        action["seconds"][:] = np.column_stack((travel, holds))
        for gain in (1., .83, .64, .45):
            action["target"][:] = np.clip(pose + gain * rows[:, :9], -1, 1) * self.mask
            fitted = (
                fit_packet_time(action, Pose(*state)) if self.fit_packet
                else retime(action, Pose(*state), 1)
            )
            if fitted is not None and rehearses(fitted, state):
                return fitted
        return None
