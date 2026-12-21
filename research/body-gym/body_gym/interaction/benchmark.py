"""Tail latency on matched Mac CPU steps including the simulator path checks."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

if os.environ.get("LOOPY_SDK_PACKAGES"):
    sys.path.append(os.environ["LOOPY_SDK_PACKAGES"])
from loopy.motion.body import Pose

from .attention import state
from .runtime import Trial


def benchmark(out):
    torch.set_num_threads(1)
    views = {a: Trial(out / "trial", a) for a in ["v62", "A", "B", "AB"]}
    actions = [
        r["history"][-1]["action"]
        for r in map(json.loads, (out / "worker.jsonl").read_text().splitlines())
        if r["history"] and r["history"][-1]["action"]["count"]
    ]
    p = Pose(right=-10, left=10)
    rng = np.random.default_rng(137)
    sensor = state((0, 0), (0, 0), [1, 0, 0], (0, 0), True, False)
    results = []
    for i in range(len(actions) * 3 + 10):
        sample = rng.standard_normal((3840, 2)).astype(np.float32) * [0.0001, 0.03]
        a = actions[i % len(actions)]
        item = {}
        for tag in rng.permutation(list(views)):
            t = views[tag]
            begin = time.perf_counter_ns()
            t.observe(sample, sensor)
            t.gate(a)
            infer = time.perf_counter_ns()
            # Always rehearse, including when the scheduling forecast would defer.
            try:
                t.proposal(a, p, p)
            except ValueError:
                break
            item[str(tag)] = [
                (infer - begin) / 1e6,
                (time.perf_counter_ns() - begin) / 1e6,
            ]
        if i >= 10 and len(item) == 4:
            results.append(item)
    if not results:
        raise RuntimeError("No matched samples")
    scores = {}
    for tag in views:
        d = np.asarray([r[tag] for r in results])
        baseline = np.asarray([r["v62"] for r in results])
        scores[tag] = dict(
            n=len(d),
            forecast_p95_ms=float(np.percentile(d[:, 0], 95)),
            p95_ms=float(np.percentile(d[:, 1], 95)),
            paired_delta_p95_ms=float(np.percentile((d - baseline)[:, 1], 95)),
        )
    (out / "latency.json").write_text(
        json.dumps(dict(summary=scores, measurements=results), indent=2)
    )
    print(scores)


if __name__ == "__main__":
    benchmark(Path(sys.argv[1]))
