"""Development-only selection, followed by a fixed test and additional speaker holdout."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

if __package__:
    from .audit import data, stats
    from .distill import corpus, predict
    from .laugh import Laugh
else:
    from audit import data, stats
    from distill import corpus, predict
    from laugh import Laugh


def partition(traces, p):
    start = 0
    for r, t, _ in traces:
        yield r, t, p[start : start + len(t)]
        start += len(t)
    assert start == len(p)


def run(ami, root, split):
    out = root / "student"
    traces = list(data(root / "evidence", split))
    if split == "dev":
        choices = [
            0.4,
            0.5,
            0.55,
            0.6,
            0.65,
            0.7,
            0.75,
            0.80,
            0.825,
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
        candidates = sorted(out.glob("*/dev.npy"))
        if len(candidates) != 12:
            raise ValueError("Incomplete grid")
        scores = []
        for path in candidates:
            p = np.load(path)
            slices = list(partition(traces, p))
            for cutoff in choices:
                scores.append(dict(name=path.parent.name, **stats(slices, cutoff)))
    else:
        lock = json.loads((out / "dev.json").read_bytes())["selected"]
        model = Laugh.load(out / "selected.pt").cuda()
        p = predict(model, corpus(ami, root / "evidence", split))
        slices = list(partition(traces, p))
        np.save(out / f"{split}.npy", p)
        scores = [dict(name=lock["name"], **stats(slices, lock["cutoff"]))]
    allowed = [
        s for s in scores if s["false_per_10min"] <= 1 and s["precision"] >= 0.80
    ]
    best = max(
        allowed or scores,
        key=lambda s: (
            (s["timely_long"], s["timely"], s["precision"])
            if allowed
            else (s["precision"], s["timely"])
        ),
    )
    if split == "dev":
        shutil.copyfile(out / best["name"] / "model.pt", out / "selected.pt")
    result = dict(
        passed=bool(allowed), selected=best, grid=scores if split == "dev" else []
    )
    (out / (split + ".json")).write_text(json.dumps(result, indent=2))
    print(split, {k: v for k, v in best.items() if k != "per_meeting"}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ami", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("split", choices=("dev", "test", "transfer"))
    args = p.parse_args()
    run(args.ami, args.out, args.split)
