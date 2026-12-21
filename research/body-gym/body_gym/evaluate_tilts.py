"""Measure spoken-directive body policies from turned starting poses in the gym."""

import argparse
import json
from pathlib import Path

import torch

from .actions import empty_action
from .controller import pack
from .env import BodyGym
from .policy import Policy, predict


@torch.inference_mode()
def run(checkpoint, bakes, hud=False):
    policy = Policy("cuda", checkpoint).eval()
    envs, observations, rows = [], [], []
    for yaw in (-24, 0, 24):
        for sign, side in ((-1, "left"), (1, "right")):
            env = BodyGym(bakes, "test", seconds=6, hud=hud)
            env.reset(seed=81100 + yaw, options={"family": "idle"})
            env.step(pack([({"yaw_deg": yaw, "height_mm": 4}, 0.8, 0.4)]))
            for _ in range(4):
                env.step(empty_action())
            env.instruct(
                f"Let your head tilt over to your {side} and hold it there.",
                affect="calm",
            )
            obs = env.observe()
            observations.append(obs)
            rows.append(
                dict(
                    side=side,
                    sign=sign,
                    initial_yaw=float(obs["state"][2]),
                    roll=[],
                    yaw=[],
                    invalid=0,
                )
            )
            envs.append(env)
    for _ in range(14):
        actions = predict(policy, observations)
        for i, (env, action, row) in enumerate(zip(envs, actions, rows, strict=True)):
            obs, _, _, _, info = env.step(action)
            observations[i] = obs
            row["roll"].append(float(obs["state"][0]))
            row["yaw"].append(float(obs["state"][2]))
            row["invalid"] += int(info["invalid"])
    for row, env in zip(rows, envs, strict=True):
        row["held_requested_side"] = all(row["sign"] * x >= 6 for x in row["roll"][-4:])
        row["max_yaw_drift_deg"] = max(abs(y - row["initial_yaw"]) for y in row["yaw"])
        env.close()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("bakes", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--hud", action="store_true")
    args = ap.parse_args()
    rows = run(args.checkpoint, args.bakes, args.hud)
    args.output.write_text(json.dumps(rows, indent=2))
    print(
        sum(r["held_requested_side"] for r in rows),
        "of",
        len(rows),
        "held at least 6 degrees for the final second",
    )


if __name__ == "__main__":
    main()
