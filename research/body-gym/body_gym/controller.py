"""Simulation-only reference source, production writer and ideal SDK linkage plant."""

import json
from dataclasses import asdict, astuple
from importlib.metadata import distribution

import numpy as np
from reachy_mini_rust_kinematics import ReachyMiniRustKinematics
from scipy.spatial.transform import Rotation

from loopy.motion.body import BodyState, Pose
from loopy.motion.expression import CLAMP, Expression, Offsets
from loopy.motion.motion import Motion
from loopy.motion.pose_goals import AXES, AXIS_LIMITS, PoseGoals

from .actions import empty_action

NAMES = tuple(AXES)
LIMIT = np.array([AXIS_LIMITS[k] for k in NAMES], dtype=np.float32)
FIELDS = tuple(Pose.__dataclass_fields__)


def body_matrix(pose):
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_euler(
        "xyz", [pose.roll, pose.pitch, pose.yaw], degrees=True
    ).as_matrix()
    mat[:3, 3] = [pose.x, pose.y, pose.z]
    return mat


def pack(goals, goal_type=PoseGoals):
    names = tuple(goal_type.axes)
    action = empty_action(len(names))
    action["count"] = len(goals)
    for i, (axes, travel, hold) in enumerate(goals):
        for key, value in axes.items():
            j = names.index(key)
            action["axes"][i, j] = 1
            action["target"][i, j] = np.clip(value / goal_type.limits[key], -1, 1)
        action["seconds"][i] = travel, hold
    return action


class Reference(Expression):
    def compose(self, now, dt, gaze_face=None):
        return self.reference


class Writer:
    def __init__(self, initial=None, *, goal_type=PoseGoals):
        self.goal_type = goal_type
        start = Pose(**(initial or {}))
        if any(
            not np.isfinite(v) or abs(v) > CLAMP[k] for k, v in asdict(start).items()
        ):
            raise ValueError("initial pose outside writer limits")
        self.motion = Motion(enabled=False, track=False, expressiveness=0)
        self.motion.expression = Reference(expressiveness=0)
        self.motion.expression.tracking = False
        self.motion.now = 0.0
        self.motion.reseed(start)
        self.motion.enabled = True
        self.motion.body.state = BodyState.AWAKE
        data = json.loads(
            distribution("reachy-mini")
            .locate_file("reachy_mini/assets/kinematics_data.json")
            .read_text()
        )
        self.kin = ReachyMiniRustKinematics(
            data["motor_arm_length"], data["rod_length"]
        )
        for m in data["motors"]:
            self.kin.add_branch(
                m["branch_position"],
                np.linalg.inv(m["T_motor_world"]),
                1 if m["solution"] else -1,
            )
        self.z = data["head_z_offset"]
        self.measured = start
        self.matrix = body_matrix(start)
        initial = self.matrix.copy()
        initial[2, 3] += self.z
        self.kin.reset_forward_kinematics(initial.tolist())
        self.cancel()

    def cancel(self):
        self.queue = iter(())
        self.reference = asdict(self.measured)
        self.plan = empty_action(len(self.goal_type.axes))
        self.remaining = 0

    def submit(self, action):
        count = int(action["count"])
        if count == 0:  # Continue a pending plan.
            return
        goals = []
        if np.asarray(action["seconds"])[:count].sum() > 2.00001:
            raise ValueError("plan exceeds two seconds")
        for i in range(count):
            axes = [
                dict(
                    axis=k,
                    value=float(action["target"][i][j] * self.goal_type.limits[k]),
                )
                for j, k in enumerate(self.goal_type.axes)
                if action["axes"][i][j]
            ]
            travel, hold = action["seconds"][i]
            goals.append(
                dict(
                    frame="absolute",
                    target=axes,
                    move_s=round(float(travel), 5),
                    hold_s=round(float(hold), 5),
                )
            )
        origin = asdict(self.measured)
        admitted = self.goal_type.parse(dict(goals=goals)).clamp_targets(
            origin, asdict(self.motion.pose)
        )
        duration = sum(w.travel + w.hold for w in admitted.waypoints) * 2
        if duration > 100:
            raise ValueError("quantized plan exceeds two seconds")
        self.queue = admitted.samples(origin, samples_per_tick=2)
        next(self.queue)
        self.remaining = duration
        self.plan = pack(
            [(dict(w.target), w.travel / 25, w.hold / 25) for w in admitted.waypoints],
            self.goal_type,
        )

    def step(self, now):
        self.reference = next(self.queue, self.reference)
        self.remaining = max(0, self.remaining - 1)
        self.motion.expression.reference = Offsets(**self.reference)
        command = self.motion.step(now, 0.02)
        desired = body_matrix(command)
        desired[2, 3] += self.z
        yaw = np.deg2rad(command.body)
        joints = self.kin.inverse_kinematics(desired.tolist(), yaw)
        matrix = np.asarray(self.kin.forward_kinematics(joints, yaw))
        if not np.isfinite(matrix).all():
            raise ValueError("nonfinite kinematics")
        matrix[2, 3] -= self.z
        self.matrix = matrix
        r, p, y = Rotation.from_matrix(matrix[:3, :3]).as_euler("xyz", degrees=True)
        self.measured = Pose(
            r, p, y, command.body, command.right, command.left, *matrix[:3, 3]
        )
        return np.asarray(astuple(self.measured), np.float32)
