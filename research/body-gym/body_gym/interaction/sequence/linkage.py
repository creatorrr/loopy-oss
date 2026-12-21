"""Separate simulated command, linkage and servo-space trajectories."""

from dataclasses import asdict, astuple

import numpy as np

from body_gym.controller import Writer, body_matrix
from loopy.motion.body import Pose
from loopy.motion.pose_goals import ConversationalGoals


def controls(w):
    p = w.motion.pose
    h = body_matrix(p)
    h[2, 3] += w.z
    yaw = np.deg2rad(p.body)
    arms = w.kin.inverse_kinematics(h.tolist(), yaw)
    values = [yaw, *arms, *np.deg2rad([-p.right, -p.left])]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite controls")
    return values


def initialized(pose, warmup=30):
    w = Writer(asdict(pose), goal_type=ConversationalGoals)
    for i in range(warmup):
        w.step((i + 1) / 50)
    return w


def replay(path, packet, warmup=30, *, conversation=False):
    w = initialized(Pose(*path[0]), warmup)
    if conversation:
        from types import SimpleNamespace

        from loopy.motion.reach import WriterCheck

        w.motion.reach = WriterCheck("refined")
        # Run exactly the stored references through Motion's conversation branch.
        # This includes its antenna acceleration limiter, even with tracking off.
        w.motion.body_policy = SimpleNamespace(
            effect=None,
            sample=lambda now, hold: Pose(**w.reference),
            request_owns_body=lambda: False,
            can_follow_face=lambda now: False,
        )
    w.submit(packet)
    if w.remaining != len(path) - 1:
        raise ValueError("schedule mismatch")
    w.queue = iter(asdict(Pose(*row)) for row in path[1:])
    cmd = [astuple(w.motion.pose)]
    observed = [astuple(w.measured)]
    motors = [controls(w)]
    for i in range(len(path) + 12):
        w.step((warmup + i + 1) / 50)
        cmd.append(astuple(w.motion.pose))
        observed.append(astuple(w.measured))
        motors.append(controls(w))
    return np.array(cmd), np.array(observed), np.array(motors)


def motor_jerk(trace):
    return (
        np.sqrt(
            np.mean(
                np.diff(np.pad(trace, ((3, 3), (0, 0)), mode="edge"), n=3, axis=0) ** 2
            )
        )
        * 50**3
    )
