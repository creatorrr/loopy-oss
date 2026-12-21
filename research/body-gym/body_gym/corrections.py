"""Collect expert labels on student-visited states in fresh training-room seeds."""

import argparse
from pathlib import Path

from .corpus import generate
from .policy import Policy, predict

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bakes", type=Path)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--episodes", type=int, default=8)
    args = ap.parse_args()
    policy = Policy("cuda", args.checkpoint).eval()
    (args.output / "corrections").mkdir(parents=True, exist_ok=True)
    for i in range(args.episodes):
        generate(
            ("corrections", i, args.bakes, args.output),
            lambda obs: predict(policy, [obs])[0],
        )
