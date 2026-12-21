"""New trajectories with the normal motion loop, calibrated pursuit path and SDK linkage."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from body_gym.controller import Writer
from train import FAMILIES, candidate, metric, world

from loopy.motion.body import Pose
from loopy.perception.attention import (
    Attention,
    FaceYawFeedback,
    GazeFollower,
    Observation,
)
from loopy.perception.face_pursuit import FacePursuit


def replay(seed, name, folder):
    scene = world(seed)
    initial = Pose(
        yaw=scene["start"][0],
        pitch=scene["start"][1],
        body=scene["body"],
        z=0.006,
        right=-12,
        left=12,
    )
    w = Writer(asdict(initial))
    for k in range(40):
        w.step(k / 50)
    m = w.motion
    m.tracking = m.expression.tracking = True
    m.attention = Attention(yaw_band=(2.6, 1.1), responsive=True)
    m.face_yaw_feedback = FaceYawFeedback()
    m.gaze_follower = GazeFollower(responsive=True, max_speed=28)
    student = name not in ("teacher", "off")
    if student:
        weight = "dagger-all" if name == "hybrid" else name
        m.face_pursuit = FacePursuit(folder / (weight + ".npz"))
        if name != "hybrid":
            m.face_pursuit.prefer_association = lambda obs, now: False
    allowed = True
    m.body_policy = SimpleNamespace(
        can_follow_face=lambda now: allowed,
        sample=lambda now, hold: (
            hold if allowed else replace(hold, yaw=12.0, pitch=-4.0)
        ),
        ears_in_motion=lambda now: False,
    )
    traces = []
    for i, true in enumerate(scene["target"]):
        tick = i * 25 // 2
        t = 10 + 0.02 * tick
        pose = np.array([w.measured.yaw, w.measured.pitch])
        main = candidate(true, pose, scene["noise"][i], scene["confidence"][i], 0.16)
        seen = main is not None and scene["shown"][i]
        candidates = [main] if seen else []
        if scene["family"] == "distractor" and 15 <= i < 34:
            other = candidate(
                np.array([-true[0], 1.0]), pose, -scene["noise"][i], 0.91, 0.185
            )
            if other is not None:
                candidates.append(other)
        allowed = bool(scene["allowed"][i])
        m.observation = Observation(
            i, t, tuple(candidates) if name != "off" else (), m.pose.yaw, pose[0]
        )
        for k in range(tick, (i + 1) * 25 // 2):
            w.step(10 + k * 0.02)
        traces.append(
            [
                *true,
                w.measured.yaw,
                w.measured.pitch,
                m.pose.yaw,
                m.pose.pitch,
                seen,
                allowed,
                m.attention.ready,
                m.gaze_follower.active,
                m.gaze_follower.active,
                len(candidates),
            ]
        )
    return np.asarray(traces)


def main(folder, challenge):
    results = {}
    modes = (
        ("teacher", "dagger-all", "hybrid")
        if challenge
        else ("off", "teacher", "dagger-all", "dagger-history")
    )
    seeds = range(24000, 24096) if challenge else range(16000, 16064)
    prefix = "challenge" if challenge else "sdk"
    for name in modes:
        z = np.stack([replay(i, name, folder) for i in seeds])
        np.savez_compressed(
            folder / (prefix + "-" + name + ".npz"), trace=z, seeds=list(seeds)
        )
        results[name] = dict(
            all=metric(z),
            by_family={k: metric(z[i::8]) for i, k in enumerate(FAMILIES)},
        )
        (folder / (prefix + ".json")).write_text(json.dumps(results, indent=2))
        print(name, results[name]["all"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--challenge", action="store_true")
    args = p.parse_args()
    main(args.folder, args.challenge)
