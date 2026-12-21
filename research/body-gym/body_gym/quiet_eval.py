"""Measure unprompted heading changes in a quiet simulated room and under an explicit hold."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .conversation_env import ConversationGym
from .decision_timing import apply_timing, worker_timings
from .personas import PROFILES
from .policy import Policy, predict


def behavior(trace):
    yaw = trace[:, 2]
    side = np.where(yaw >= 10, 1, np.where(yaw <= -10, -1, 0))
    outside = side[side != 0]
    return dict(
        scans=int(bool(len(outside))) + int(np.count_nonzero(np.diff(outside))),
        first_s=float(np.flatnonzero(side)[0] / 50) if len(outside) else None,
        both_sides=bool(np.any(side > 0) and np.any(side < 0)),
        head_yaw_travel=float(np.ptp(yaw)),
    )


def run(args):
    cv2.setNumThreads(1)
    net = Policy("cuda", args.checkpoint).eval()
    timings = worker_timings(args.worker_timing)
    rows = []
    # Matched perch, same background and noise, with only the requested mode varied.
    for condition, strength in (("low", 0.25), ("high", 0.85), ("held", 0.85)):
        envs = []
        active = {}
        for i, k in enumerate(PROFILES):
            env = ConversationGym(
                args.corpus,
                args.bakes,
                args.voices,
                split="test",
                hud=True,
                reward_mode="events",
            )
            env.reset(options={"episode": f"159-0-{k}"})
            scene = env.env
            scene.events.clear()
            scene.directives.clear()
            scene.beats.clear()
            scene.ticks = min(scene.ticks, 50 * 48)
            scene.explore = strength
            scene.room[:] = (
                np.random.default_rng(527)
                .normal(0, 0.001, scene.room.shape)
                .astype(np.float32)
            )
            scene.own.fill(0)
            if condition == "held":
                scene.directive(0, "Hold your head still.", "hold")
            env.quiet = []
            env.cues = []
            envs.append(env)
            active[i] = env.observation()
        while active:
            ids = list(active)
            actions = predict(net, list(active.values()))
            for i, a in zip(ids, actions, strict=True):
                apply_timing(envs[i], net, active[i], timings)
                obs, _, _, done, _ = envs[i].step(a)
                if done:
                    del active[i]
                else:
                    active[i] = obs
        for k, e in zip(PROFILES, envs, strict=True):
            rows.append(
                dict(condition=condition, profile=k, **behavior(e.trace[: e.env.ticks]))
            )
            e.close()
        print(condition, flush=True)
    report = {}
    for cond in ("low", "high", "held"):
        selected = [r for r in rows if r["condition"] == cond]
        report[cond] = dict(
            scanned=sum(r["scans"] > 0 for r in selected),
            both_sides=sum(r["both_sides"] for r in selected),
            scans=sum(r["scans"] for r in selected),
            max_yaw_travel=max(r["head_yaw_travel"] for r in selected),
        )
    report["high_more_than_low"] = sum(
        hi["scans"] > lo["scans"] for hi, lo in zip(rows[8:16], rows[:8], strict=True)
    )
    args.output.write_text(json.dumps(dict(summary=report, rows=rows), indent=2))
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("corpus", "bakes", "voices", "checkpoint", "worker_timing", "output"):
        p.add_argument(arg, type=Path)
    run(p.parse_args())
