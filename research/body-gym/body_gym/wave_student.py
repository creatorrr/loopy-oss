"""Numeric wave inputs and outputs shared by supervised motor experiments."""

import numpy as np

from loopy.contracts.embodiment import WAVE_VARIANTS
from loopy.motion.body import Pose

from .actions import empty_action
from .wave_variations import AXES, LIMIT
from .waypoint_timing import fit_packet_time

SHAPES = (
    "full",
    "accent",
    "accent_with_torso",
    "relieved",
    "compact",
    "bow",
    "bow_with_torso",
    "align_then_bow",
)
MOTOR_AXES = [
    AXES.index(name)
    for name in (
        "roll_deg",
        "pitch_deg",
        "height_mm",
        "body_yaw_deg",
        "right_antenna_deg",
        "left_antenna_deg",
    )
]
MOTOR_SCALE = np.array([15.0, 15.0, 6.0, 12.0, 35.0, 35.0])
TIME_SCALE = np.array([0.45, 0.10])
POSE_SCALE = np.array([20.0, 25.0, 50.0, 45.0, 100.0, 100.0, 0.012, 0.012, 0.012])


def context(state, command, style, modes, tempo, name):
    c, m = np.asarray(command), np.asarray(state)
    return np.r_[
        c / POSE_SCALE,
        (m - c) / POSE_SCALE,
        (c[2] - c[3]) / 40.0,
        modes,
        tempo,
        np.eye(10)[style],
        np.eye(len(WAVE_VARIANTS))[WAVE_VARIANTS.index(name)],
    ].astype(np.float32)


def origin_axes(command):
    return np.asarray(command)[[0, 1, 8, 3, 4, 5]] * [1.0, 1.0, 1000.0, 1.0, 1.0, 1.0]


def motor_vector(action, command):
    origin = origin_axes(command)
    delta = np.where(
        action["axes"][:, MOTOR_AXES],
        action["target"][:, MOTOR_AXES] * LIMIT[MOTOR_AXES] - origin,
        0.0,
    )
    return (
        np.column_stack((delta / MOTOR_SCALE, action["seconds"] / TIME_SCALE))
        .astype(np.float32)
        .ravel()
    )


def candidate_vector(shape, action, command):
    return np.r_[
        motor_vector(action, command), np.eye(len(SHAPES))[SHAPES.index(shape)]
    ].astype(np.float32)


def student_packet(vector, command):
    values = np.asarray(vector).reshape(4, 8)
    delta = values[:, :6] * MOTOR_SCALE
    # Constrain the release exactly as in the v60 supervised head. The torso
    # may finish closer to the acquired gaze than it started.
    delta[-1, [0, 1, 2, 4, 5]] = 0.0
    mask = np.ones(6, bool)
    mask[3] = np.abs(delta[:, 3]).max() >= 0.6
    action = empty_action(9)
    action["count"] = 4
    action["axes"][:, MOTOR_AXES] = mask
    action["target"][:, MOTOR_AXES] = np.where(
        mask, np.clip((origin_axes(command) + delta) / LIMIT[MOTOR_AXES], -1, 1), 0.0
    )
    action["seconds"][:, 0] = np.clip(values[:, 6] * TIME_SCALE[0], 0.08, 0.80)
    action["seconds"][:, 1] = (
        np.rint(np.clip(values[:, 7] * TIME_SCALE[1], 0.0, 0.20) * 25) / 25
    )
    return fit_packet_time(action, Pose(*command))


class WaveStudent:
    """Run a trained wave head in NumPy, outside the backbone's token loop."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.mode = str(data["mode"])
            self.layers = [
                (data[f"{i}.weight"].T.copy(), data[f"{i}.bias"].copy())
                for i in (0, 2, 4)
            ]
        if self.mode not in (
            "direct_blind",
            "direct",
            "phase",
            "no_pose",
            "feasible",
            "joint",
            "return",
            "quality",
            "visibility",
            "visibility_guard",
        ):
            raise ValueError("unknown wave student mode")
        self.direct = self.mode in ("direct_blind", "direct", "phase")
        expected = 36 if self.direct else 76
        for weight, bias in self.layers:
            if (
                weight.ndim != 2
                or bias.ndim != 1
                or weight.shape != (expected, len(bias))
                or not (np.isfinite(weight).all() and np.isfinite(bias).all())
            ):
                raise ValueError("invalid wave student layer")
            expected = len(bias)
        if expected != (33 if self.direct else 2):
            raise ValueError("invalid wave student output")

    def output(self, x, candidates=None):
        x = np.asarray(x, dtype=np.float32)
        if self.mode in ("direct_blind", "no_pose"):
            x = x.copy()
            if self.direct:
                x[..., -3:] = 0
            else:
                x[..., :19] = 0
        if not self.direct:
            shape = candidates.shape[:-1] + (x.shape[-1],)
            x = np.concatenate(
                (np.broadcast_to(x[..., None, :], shape), candidates), axis=-1
            )
        for i, (weight, bias) in enumerate(self.layers):
            x = x @ weight + bias
            if i < 2:
                x = np.maximum(0, x)
        if self.direct:
            return x
        probs = 1 / (1 + np.exp(-np.clip(x, -40, 40)))
        if self.mode == "feasible":
            return probs[..., 0]
        if self.mode == "return":
            return probs[..., 1]
        if self.mode in ("quality", "visibility", "visibility_guard"):
            penalty = {"quality": 0.0, "visibility": 0.22, "visibility_guard": 0.55}[
                self.mode
            ]
            return probs[..., 1] - penalty * (1 - probs[..., 0]) ** 4
        return probs[..., 0] * probs[..., 1]
