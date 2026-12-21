"""Select one shape-fit radius on the development gestures, using the same knots."""

import json
import sys
from collections import Counter
from dataclasses import astuple
from pathlib import Path
from time import perf_counter

import numpy as np

from loopy.motion.body import Pose
from loopy.motion.reach import WriterCheck

from ..runtime import jerk, rehearse
from ..shape import SCALE
from . import brake, continuous
from .spline import pins


def study(root):
    check = WriterCheck("refined")
    trials = {r: [] for r in [3, 5, 7, 10]}
    for file in sorted((root / "fresh/paired").glob("*.json")):
        events = json.loads(file.read_bytes())["events"]
        with np.load(file.with_suffix(".npz")) as data:
            x = data["commands"]
            y = data["measured"]
        for e in events:
            if e["status"] != "admitted" or e.get("shape") != "brake":
                continue
            t = e["start"]
            pose = Pose(*x[t])
            old, packet = rehearse(e["action"], Pose(*y[t]), pose, check)
            prev = x[t - 3 : t]
            current, _ = brake.checked(old, packet, pose, check, 4, prev)
            base = jerk(current)
            if base < 1e-5:
                continue
            for r in trials:
                start = perf_counter()
                path, source = continuous.checked(
                    old, packet, pose, check, 4, prev, radius=r
                )
                elapsed = (perf_counter() - start) * 1000
                hard = pins(old, packet)
                assert np.array_equal(old[hard], path[hard])
                size = np.linalg.norm((current - np.array(astuple(pose))) / SCALE)
                deviation = np.linalg.norm((path - current) / SCALE) / size
                trials[r].append(
                    dict(
                        key=file.stem,
                        at=t,
                        intent=e["decision"],
                        ratio=jerk(path) / base,
                        deviation=float(deviation),
                        ms=elapsed,
                        source=source,
                    )
                )
    stats = {}
    for r, rows in trials.items():
        stats[r] = dict(
            n=len(rows),
            objective=float(
                np.mean([i["ratio"] + 1.25 * i["deviation"] for i in rows])
            ),
            median=float(np.median([i["ratio"] for i in rows])),
            p95=float(np.percentile([i["ms"] for i in rows], 95)),
            sources=Counter(i["source"] for i in rows),
        )
    selected = min(stats, key=lambda k: stats[k]["objective"])
    print(selected, stats, flush=True)
    (root / "continuity.json").write_text(
        json.dumps(
            dict(selected=selected, scores=stats, rows=trials),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    study(Path(sys.argv[1]))
