"""Shape posture, head roll and antenna movement during a visually grounded glance."""

from copy import deepcopy

import numpy as np

from .conversation_contract import AXES, IDLE
from .style_bank import LIMIT
from .waypoint_timing import rehearses

CHANNELS = [
    AXES.index(name) for name in ("roll_deg", "right_antenna_deg", "left_antenna_deg")
]
ANGLE_SCALE = np.array([20.0, 75.0, 75.0])
POSITION = [AXES.index(name) for name in ("forward_mm", "lateral_mm", "height_mm")]
YAW = AXES.index("yaw_deg")


def face_target(angles, left):
    """Reflect roll and the oppositely signed antenna pair about the body midline."""
    return angles if left else -angles[..., [0, 2, 1]]


def features(state, modes, style, left):
    valence, arousal, exploration = modes
    start = face_target(np.asarray(state)[[0, 4, 5]], left) / ANGLE_SCALE
    personality = np.eye(10)[style]
    return np.r_[
        1.0,
        valence,
        arousal,
        exploration,
        arousal * exploration,
        personality,
        personality * exploration,
        start,
        start * exploration,
        abs(state[2] - state[3]) / 40.0,
        state[1] / 25.0,
    ]


def approach_targets(plan, reach_and_lift):
    """Express a three-beat peek in the direction of the planned world-frame gaze."""
    yaw = np.deg2rad(plan["target"][:3, YAW] * LIMIT[YAW])
    reach, lift = reach_and_lift.T
    # Absolute positions keep successive glances from ratcheting the head forward.
    return np.column_stack((reach * np.cos(yaw), reach * np.sin(yaw), 1.0 + lift))


class GazeExpression:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as model:
            self.weights = model["weights"]
            self.approach = model.get("approach_weights")
            self.exploration_power = float(model.get("exploration_power", 0.0))
            self.dwell = (
                float(model["dwell_seconds"]) if "dwell_seconds" in model else None
            )
        if self.weights.shape != (33, 9) or not np.isfinite(self.weights).all():
            raise ValueError("invalid gaze expression weights")
        if self.approach is not None and (
            self.approach.shape not in ((33, 6), (33, 12))
            or not np.isfinite(self.approach).all()
        ):
            raise ValueError("invalid gaze approach weights")
        if not 0 <= self.exploration_power <= 4:
            raise ValueError("invalid gaze exploration response")
        if self.dwell is not None and not 0 <= self.dwell <= 2:
            raise ValueError("invalid visual dwell duration")

    def resume_scan(self, action, observation):
        """Allow the glance to settle, then fit a spontaneous scan to the new posture."""
        elapsed = observation.get("visual_settled_for")
        if (
            self.dwell is None
            or elapsed is None
            or not action["count"]
            or set(action) != {"count", "axes", "target", "seconds"}
            or observation["instruction"] != IDLE
            or observation.get("playback_turn")
            or observation.get("sound_direction", [0, 0])[1]
            or np.max(np.abs(observation["audio"]), initial=0) > 0.01
            or np.max(np.abs(observation["own_audio"]), initial=0) > 0.01
        ):
            return action
        from loopy.motion.body import Pose

        from .actions import empty_action, json_action
        from .waypoint_timing import retime

        if elapsed < self.dwell:
            return json_action(empty_action(9))
        proposed = {k: np.asarray(v) if k != "count" else v for k, v in action.items()}
        state = observation["state"]
        if rehearses(proposed, state):
            return action
        slower = retime(proposed, Pose(*state), 1.0)
        if slower is not None and rehearses(slower, state):
            return json_action(slower)
        return action

    def apply(self, base, observation, left, style):
        if style is None:
            return base
        state = observation["state"]
        vector = features(state, observation["modes"], style, left)
        predicted = np.einsum("i,ij->j", vector, self.weights).reshape(3, 3)
        target = face_target(predicted * ANGLE_SCALE, left) / LIMIT[CHANNELS]
        if not np.isfinite(target).all():
            return base
        original = base["target"][:3, CHANNELS]
        exploration = np.clip(observation["modes"][2] / 0.90, 0.0, 1.0)
        target = original + exploration**self.exploration_power * (target - original)
        # At a clearance boundary the antennas can still express the glance.
        for roll_gain, ear_gain in ((1.0, 1.0), (0.45, 1.0), (0.0, 1.0), (0.0, 0.55)):
            plan = deepcopy(base)
            gain = np.array([roll_gain, ear_gain, ear_gain])
            plan["target"][:3, CHANNELS] = np.clip(
                original + gain * (target - original), -1, 1
            )
            if rehearses(plan, state):
                break
        else:
            plan = base
        if self.approach is None or exploration == 0:
            return plan
        movement = np.einsum("i,ij->j", vector, self.approach).reshape(3, -1)
        if not np.isfinite(movement).all():
            return plan
        reference = plan["target"][:3]
        desired = reference.copy()
        desired[:, POSITION] = approach_targets(plan, movement[:, :2]) / LIMIT[POSITION]
        if movement.shape[1] == 4:
            pitch = AXES.index("pitch_deg")
            roll = AXES.index("roll_deg")
            desired[:, pitch] += movement[:, 2] / LIMIT[pitch]
            desired[:, roll] *= 1.0 + movement[:, 3]
        for gain in (exploration, 0.5 * exploration):
            peek = deepcopy(plan)
            peek["target"][:3] = np.clip(
                reference + gain * (desired - reference), -1, 1
            )
            if rehearses(peek, state):
                return peek
        return plan
