"""Score the actual 240 ms cadence, suppression and 120 ms simulated service delay."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .fit_laugh import average_precision, load, predict
    from .laugh import Laugh
else:
    from fit_laugh import average_precision, load, predict
    from laugh import Laugh


class Trigger:
    def __init__(self, threshold):
        self.threshold = threshold
        self.next = -1
        self.armed = True

    def update(self, t, p):
        if p < 0.25:
            self.armed = True
        if t >= self.next and self.armed and p >= self.threshold:
            self.armed = False
            self.next = t + 3.0
            return True
        return False


def bouts(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1] + 0.6:
            out[-1][1] = max(b, out[-1][1])
        else:
            out.append([a, b])
    return out


def evaluate(records, cutoff):
    rows = []
    delay = []
    timely = total = long = fast = false = 0
    seconds = 0.0
    for key, span, intervals, t, p in records:
        events = bouts(intervals)
        trigger = Trigger(cutoff)
        fired = [a for a, v in zip(t, p, strict=True) if trigger.update(a, v)]
        matched = set()
        nf = 0
        nl = sum(b - a >= 0.8 for a, b in events)
        nt = 0
        for u in fired:
            i = next(
                (
                    j
                    for j, (a, b) in enumerate(events)
                    if a <= u <= b + 0.30 and j not in matched
                ),
                None,
            )
            if i is None:
                nf += 1
                continue
            matched.add(i)
            a, b = events[i]
            dt = u + 0.12 - a
            delay.append(dt)
            if dt <= min(1.2, b - a + 0.1):
                nt += 1
                fast += int(b - a >= 0.8)
        seconds += span
        total += len(events)
        long += nl
        timely += nt
        false += nf
        rows.append(
            dict(key=key, n=len(events), detected=len(matched), timely=nt, false=nf)
        )
    return dict(
        cutoff=cutoff,
        seconds=seconds,
        events=total,
        detected=len(delay),
        timely=timely,
        false=false,
        false_per_10min=false * 600 / seconds,
        precision=len(delay) / max(1, len(delay) + false),
        recall=len(delay) / max(1, total),
        long_bouts=long,
        timely_long=fast,
        median_s=float(np.median(delay)) if delay else None,
        per_meeting=rows,
    )


def run(root, out, split):
    x, y, _, where = load(root, split, "cuda")
    ids = np.concatenate([np.arange(a + 83, b, 12) for _, a, b in where])
    batch = (x, y, torch.tensor(ids, device=x.device), where)
    rows = []
    models = (
        [out / "selected.pt"] if split == "test" else sorted(out.glob("*/model.pt"))
    )
    if split == "dev" and len(models) != 6:
        raise ValueError("Require three seeds per model")
    for f in models:
        net = Laugh.load(f).cuda()
        p, truth = predict(net, batch)
        ap = average_precision(p, truth)
        data = []
        for r, a, b in where:
            mask = (ids >= a) & (ids < b)
            t = (ids[mask] - a + 1) / 50
            intervals = [q for q in r["intervals"] if q[1] >= t[0] and q[0] <= t[-1]]
            data.append((r["name"], float(t[-1] - t[0]), intervals, t, p[mask]))
        choices = (
            [json.loads((out / "dev.json").read_bytes())["selected"]["cutoff"]]
            if split == "test"
            else [
                0.50,
                0.60,
                0.70,
                0.75,
                0.8,
                0.85,
                0.875,
                0.90,
                0.925,
                0.95,
                0.975,
                0.99,
                0.995,
                0.999,
            ]
        )
        for cutoff in choices:
            rows.append(dict(name=f.parent.name, ap=ap, **evaluate(data, cutoff)))
    candidates = [
        r for r in rows if r["false_per_10min"] <= 1 and r["precision"] >= 0.8
    ]
    winner = max(
        candidates or rows,
        key=lambda r: (
            (r["timely_long"], r["timely"], r["precision"], r["ap"])
            if candidates
            else (r["precision"], r["timely"], r["ap"])
        ),
    )
    if split == "dev":
        shutil.copyfile(out / winner["name"] / "model.pt", out / "selected.pt")
    result = dict(
        passed=bool(candidates), selected=winner, grid=rows if split == "dev" else []
    )
    (out / (split + ".json")).write_text(json.dumps(result, indent=2))
    print(result["passed"], {k: v for k, v in winner.items() if k != "per_meeting"})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("split", choices=("dev", "test"))
    a = p.parse_args()
    run(a.root, a.out, a.split)
