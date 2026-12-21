"""Select a demonstrated emotional performance from Loopy's current posture."""

import numpy as np

from loopy.motion.expression import SLEW
from loopy.motion.pose_goals import ConversationalGoals

from .waypoint_timing import rehearses

LIMITS = np.array(list(ConversationalGoals.limits.values()))
SPEEDS = np.array(
    [SLEW[field] * scale for field, _, scale in ConversationalGoals.axes.values()]
)


class StateRetrieval:
    def __init__(self, group, weights, attempts=0):
        self.weights = np.asarray(weights, dtype=float)
        if (
            self.weights.shape != (6,)
            or not np.isfinite(self.weights).all()
            or (self.weights < 0).any()
        ):
            raise ValueError("Invalid emotional performance retrieval weights")
        if type(attempts) is not int or not 0 <= attempts <= 8:
            raise ValueError("Invalid number of emotional performance rehearsals")
        self.attempts = attempts
        plans = [row["action"] for row in group["rows"]]
        self.first = np.array([a["target"][0] for a in plans])
        self.active = np.array([a["axes"][0] for a in plans], dtype=bool)
        self.travel = np.array([a["seconds"][0][0] for a in plans])

    def select(self, group, pose, modes, incumbent, state):
        if self.attempts and rehearses(group["rows"][incumbent]["action"], state):
            return incumbent
        # Keep the personality that the prompt and mode matcher selected.
        system = group["system_index"]
        ids = np.flatnonzero(system == system[incumbent])
        origins = group["origins"][ids]
        delta = np.abs(origins - pose)
        mood = np.abs(group["modes"][ids] - modes)
        original_cost = mood @ [1.3, 2.8, 0.35] + 1.5 * delta.mean(axis=1)
        # Shell clearance changes with the yaw difference between the head and torso.
        relative_yaw = (origins[:, 0] - pose[0]) * LIMITS[0] - (
            origins[:, 3] - pose[3]
        ) * LIMITS[3]
        # A cosine interpolation reaches its highest speed midway through travel.
        first_leg = np.where(
            self.active[ids], np.abs(self.first[ids] - pose) * LIMITS / SPEEDS, 0
        )
        peak_speed = (
            first_leg.max(axis=1) * np.pi / (2 * np.maximum(self.travel[ids], 0.001))
        )
        features = np.column_stack(
            (
                original_cost,
                np.abs(relative_yaw) / 30,
                delta[:, [1, 2, 4, 7, 8]].mean(axis=1),
                delta[:, 5:7].mean(axis=1),
                np.maximum(0, peak_speed - 0.95),
                mood[:, 1],
            )
        )
        costs = features @ self.weights
        if not self.attempts:
            return int(ids[np.argmin(costs)])
        ranked = ids[np.argsort(costs, kind="stable")]
        for i in ranked[ranked != incumbent][: self.attempts]:
            if rehearses(group["rows"][i]["action"], state):
                return int(i)
        return incumbent
