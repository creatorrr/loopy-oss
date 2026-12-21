"""Freeze a command-aware interpolation budget on the training motions only."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from loopy.motion.reach import WriterCheck

from ..panel import BASE
from ..runtime import rehearse
from .motion_check import cases, compare, norm
from .writer_curve import choose, cost

OPTIONS = {
    "previous": dict(spans=(2, 3, 4, 5, 7)),
    "compact": dict(spans=(2, 4, 7), command=(3,)),
    "medium": dict(spans=(2, 3, 4, 5, 7), command=(3,)),
    "broad": dict(spans=(2, 3, 4, 5, 7), command=(2, 4, 7)),
    "long": dict(spans=(2, 3, 4, 5, 7, 10, 14), command=(2, 4, 7)),
}


def study(path):
    trials = {key: [] for key in OPTIONS}
    check = WriterCheck("refined")
    for key, pose, action in cases(BASE / "loopy-new-emotions-v61/episodes/train"):
        try:
            x, p = rehearse(action, pose, pose, check)
        except ValueError:
            continue
        prev = np.tile(x[0], (3, 1))
        reference = cost(x, prev).sum()
        if reference < 1e-12 or norm(x) < 1e-4:
            continue
        for name, args in OPTIONS.items():
            start = perf_counter()
            y = choose(x, p, prev, **args)
            elapsed = 1000 * (perf_counter() - start)
            ratio = float(np.sqrt(cost(y, prev).sum() / reference))
            info = compare(x, y, p)
            trials[name].append(dict(key=key, ratio=ratio, elapsed=elapsed, **info))
    scores = {}
    for k, rows in trials.items():
        ratio = np.array([r["ratio"] for r in rows])
        mean = float(ratio.mean())
        elapsed = float(np.percentile([r["elapsed"] for r in rows], 95))
        # Allow up to 0.1 percentage points less mean improvement per saved proposal.
        num = len(OPTIONS[k]["spans"]) + 2 * len(OPTIONS[k].get("command", ()))
        scores[k] = dict(
            n=len(ratio),
            mean=mean,
            median=float(np.median(ratio)),
            p95_ms=elapsed,
            objective=mean + num * 0.001,
        )
    choice = min(scores, key=lambda k: scores[k]["objective"])
    print(choice, scores, flush=True)
    path.mkdir(parents=True, exist_ok=True)
    (path / "selection.json").write_text(
        json.dumps(
            dict(choice=choice, args=OPTIONS[choice], scores=scores, trials=trials),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    study(Path(sys.argv[1]))
