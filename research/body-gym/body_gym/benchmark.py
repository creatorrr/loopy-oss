"""Time warm, synchronized end-to-end policy decisions from a saved observation."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .policy import Policy, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("observation", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--calls", type=int, default=12)
    args = ap.parse_args()
    obs = json.loads(args.observation.with_suffix(".json").read_text())
    with np.load(args.observation) as data:
        obs.update(rgb=data["rgb"], audio=data["audio"])
    policy = Policy(args.device, args.checkpoint).eval()
    times = []
    for i in range(args.calls + 1):
        start = time.perf_counter()
        predict(policy, [obs])
        if args.device == "mps":
            torch.mps.synchronize()
        elif args.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if i:
            times.append(elapsed)
    result = dict(
        device=args.device,
        calls=len(times),
        seconds=times,
        p50=float(np.median(times)),
        p95=float(np.percentile(times, 95)),
        within_250ms=sum(t <= 0.25 for t in times),
    )
    args.output.write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
