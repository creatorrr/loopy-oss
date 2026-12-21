"""Offline timing of the added readout, after the existing Gemma pass."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from loopy.perception.mirror_policy import MirrorPolicy, Sample

from .director import Director


def distribution(x):
    return dict(
        n=len(x),
        median_ms=float(np.median(x)),
        p95_ms=float(np.percentile(x, 95)),
        max_ms=max(x),
    )


@torch.inference_mode()
def measure(root, device):
    torch.set_num_threads(1)
    torch.manual_seed(731)
    actor = Director(root / "evidence/director.npz").to(device)
    mirror = MirrorPolicy(root / "calibrated/policy.npz")
    samples = []
    social = []
    clauses = []
    hidden = torch.randn((1, 96, 2560), device=device)
    mask = torch.arange(96, device=device).reshape(1, -1)
    mask = (mask > 25) & (mask < 76)
    expected = actor.read(hidden, mask)
    later = actor.read(hidden, mask, clause=True)
    for i in range(210):
        stamp = time.perf_counter_ns()
        y = actor.read(hidden, mask)
        duration = (time.perf_counter_ns() - stamp) * 1e-6
        stamp = time.perf_counter_ns()
        z = actor.read(hidden, mask, clause=True)
        extra = (time.perf_counter_ns() - stamp) * 1e-6
        if (
            y.shape != (17,)
            or z.shape != (18,)
            or not np.allclose(expected, y, atol=1e-5)
            or not np.allclose(later, z, atol=1e-5)
        ):
            raise ValueError("unstable readout")
        row = Sample(i * 0.25, 14.0 + np.sin(i), 0.19, 0.20, 0.9)
        stamp = time.perf_counter_ns()
        mirror.observe(row)
        ms = (time.perf_counter_ns() - stamp) * 1e-6
        if i >= 10:
            samples.append(duration)
            clauses.append(extra)
            social.append(ms)
    result = dict(
        device=device,
        head=distribution(samples),
        clause=distribution(clauses),
        camera_cpu=distribution(social),
    )
    print(result)
    (root / ("final-timing-" + device + ".json")).write_text(
        json.dumps(result, indent=2)
    )


if __name__ == "__main__":
    measure(Path(sys.argv[1]), sys.argv[2])
