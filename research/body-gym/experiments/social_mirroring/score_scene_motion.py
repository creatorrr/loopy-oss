"""Measure style-conditioned gesture travel, release and low-priority idle motion."""

import argparse
import json
from pathlib import Path

import numpy as np
from body_gym.conversation_contract import AXES, FACTOR, FIELD

from loopy.motion.pose_goals import ConversationalGoals


def motor(row):
    action = row["action"]
    n = action["count"]
    origin = np.asarray(row["state"])[FIELD] * FACTOR
    pose = origin.copy()
    path = [origin]
    duration = 0.0
    speeds = []
    limits = np.array([ConversationalGoals.limits[a] for a in AXES])
    for i in range(n):
        next_pose = np.where(
            action["axes"][i], np.array(action["target"][i]) * limits, pose
        )
        travel, hold = action["seconds"][i]
        duration += travel + hold
        if travel:
            speeds.append(np.abs(next_pose - pose) / travel)
        path.append(next_pose)
        pose = next_pose
    path = np.array(path)
    spans = np.ptp(path, axis=0)
    speed = np.max(speeds, axis=0) if speeds else np.zeros_like(spans)
    return dict(
        actor=row["actor"],
        split=row["split"],
        video=row["video"],
        tick=row["tick"],
        case=row["case"],
        style=row["style"],
        arousal=row["arousal"],
        duration_s=duration,
        extent=dict(zip(AXES, spans.tolist(), strict=True)),
        peak_segment_mean_speed=dict(zip(AXES, speed.tolist(), strict=True)),
        endpoint_delta=dict(zip(AXES, (pose - origin).tolist(), strict=True)),
    )


def idle(episode):
    steps = episode["steps"]
    start = episode["initial"]
    measured = np.asarray([r["measured"] for r in steps])
    yaw, body, right, left = measured[:, 2:6].T
    free = np.array([r["allowed"] for r in steps], bool)
    glance = np.array([r["idle"]["glance_deg"] for r in steps])
    balanced = free & (abs(glance) < 0.01)
    return dict(
        split=episode["split"],
        seed=episode["seed"],
        initial_yaw=start["yaw"],
        exploration_strength=episode["exploration_strength"],
        peak_glance_deg=float(np.max(abs(glance))),
        median_heading_error_outside_glance_deg=float(
            np.median(abs(yaw[balanced] - start["yaw"]))
        ),
        final_body_offset_from_half_gaze_deg=float(body[-1] - yaw[-1] / 2),
        antenna_span_change_deg=float(np.ptp(left - right)),
        torso_range_during_hold_deg=float(np.ptp(body[~free])),
        active_idle_ticks_during_hold=sum(
            r["idle"]["active"] and not r["allowed"] for r in steps
        ),
    )


def run(root):
    for name, fn in [("paired-motor", motor), ("idle-rollouts", idle)]:
        with (
            (root / (name + ".jsonl")).open() as source,
            (root / (name + "-scores.jsonl")).open("w") as dest,
        ):
            for row in source:
                dest.write(json.dumps(fn(json.loads(row))) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
