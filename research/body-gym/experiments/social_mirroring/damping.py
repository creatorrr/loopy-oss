"""Measure idle half-time, drift and takeover with the same pose and seed."""

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from body_gym.controller import Writer

from loopy.motion.body import Pose
from loopy.motion.idle import IdleMotion
from loopy.motion.pose_goals import ConversationalGoals
from loopy.motion.reach import WriterCheck


def controller(name, seed):
    idle = IdleMotion(random.Random(seed))
    if name == "baseline":
        idle.balance_rest_s = (1.5, 4.0)
        idle.balance_tau_s = (8.0, 12.0)
    return idle


def half_times(name):
    check = WriterCheck()
    halves, residuals, drift = [], [], 0.0
    for yaw in (-30.0, -15.0, 0.0, 15.0, 30.0):
        for side in (-1, 1):
            for seed in range(6):
                offset = side * (14.0 if yaw else 24.0)
                initial = Pose(yaw=yaw, body=yaw / 2 + offset, pitch=-2.0, z=0.004)
                idle, pose, half = controller(name, seed), initial, None
                for tick in range(2250):
                    pose = idle.step(
                        tick / 50,
                        pose,
                        explore=0,
                        can_glance=False,
                        goal_clear=check.goal_clear,
                    )
                    residual = abs(idle.center - yaw / 2) / abs(offset)
                    if half is None and residual <= 0.5:
                        half = tick / 50
                    drift = max(drift, abs(pose.yaw - yaw))
                halves.append(half)
                residuals.append(residual)
    observed = [t for t in halves if t is not None]
    return dict(
        cases=len(halves),
        halved=len(observed),
        median_halving_s=float(np.median(observed)),
        median_residual=float(np.median(residuals)),
        max_command_heading_drift_deg=drift,
    )


def measured(name, side):
    start = Pose(yaw=0.0, body=24.0 * side, pitch=-2.0, z=0.004)
    writer = Writer(asdict(start), goal_type=ConversationalGoals)
    for tick in range(35):
        writer.step(tick / 50)
    writer.motion.tracking = True
    idle = writer.motion.idle_motion = controller(name, 7)
    free, held = True, start
    writer.motion.body_policy = SimpleNamespace(
        can_follow_face=lambda now: free,
        sample=lambda now, hold: hold if free else held,
        ears_in_motion=lambda now: False,
        visual_yields=lambda now: False,
        exploration=0.0,
        pending_cue=None,
    )
    angles, during_hold = [], []
    for tick in range(2250):
        if tick == 1400:
            free, held = False, writer.measured
        if tick == 1500:
            free = True
        pose = writer.step(1 + tick / 50)
        angles.append(pose[2])
        if 1400 <= tick < 1500:
            assert not idle.status()["active"]
            during_hold.append(pose[3])
    assert abs(writer.measured.body - start.body) > 5
    return np.array(angles), float(np.ptp(during_hold))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = {name: half_times(name) for name in ("baseline", "faster")}
    for side in (-1, 1):
        old, _ = measured("baseline", side)
        new, hold = measured("faster", side)
        results[str(side)] = dict(
            added_measured_yaw_deg=float(np.max(np.abs(old - new))),
            torso_hold_range_deg=hold,
        )
    args.output.write_text(json.dumps(results, indent=2))
    print(json.dumps(results), flush=True)
