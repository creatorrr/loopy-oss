"""Count ambiguous point events without ever awarding a hit for them."""

import json
import sys
from pathlib import Path

import numpy as np

if __package__:
    from .score_laugh import Trigger, bouts, evaluate
else:
    from score_laugh import Trigger, bouts, evaluate


def data(folder, split):
    for row in json.loads((folder / "catalog.json").read_bytes()):
        if row["split"] != split:
            continue
        with np.load(folder / (row["name"] + ".npz")) as f:
            yield row, f["t"], f["z"]


def stats(traces, cutoff):
    ambiguous = 0
    records = []
    for r, t, p in traces:
        events = bouts(r["intervals"])
        trigger = Trigger(cutoff)
        seen = set()
        for u, v in zip(t, p, strict=True):
            if not trigger.update(u, v):
                continue
            i = next(
                (
                    j
                    for j, (a, b) in enumerate(events)
                    if a <= u <= b + 0.30 and j not in seen
                ),
                None,
            )
            if i is None:
                ambiguous += int(any(abs(point - u) <= 0.60 for point in r["points"]))
            else:
                seen.add(i)
        records.append((r["name"], float(t[-1]), r["intervals"], t, p))
    result = evaluate(records, cutoff)
    result["ambiguous"] = ambiguous
    result["false_without_nearby_point"] = result["false"] - ambiguous
    return result


def compare(folder, split):
    records = list(data(folder / "evidence", split))
    candidates = {
        "conv": (0.95, lambda z: z[:, 0]),
        "yam": (0.75, lambda z: z[:, 2]),
        "zen": (0.995, lambda z: z[:, 6:9].mean(1)),
    }
    out = {}
    for name, (cut, func) in candidates.items():
        out[name] = stats([(r, t, func(z)) for r, t, z in records], cut)
    return out


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    report = {s: compare(folder, s) for s in ["dev", "test"]}
    (folder / "point-audit.json").write_text(json.dumps(report, indent=2))
    for split, rs in report.items():
        for k, r in rs.items():
            print(
                split,
                k,
                {m: r[m] for m in ("detected", "false", "ambiguous", "timely")},
            )
