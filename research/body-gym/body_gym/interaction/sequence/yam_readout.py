"""Fit and select a causal laughter detector using only AMI training and development.
An unmodified AudioSet score and two small linear probes compete at a fixed precision.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .fit_laugh import average_precision, files
    from .score_laugh import evaluate
else:
    from fit_laugh import average_precision, files
    from score_laugh import evaluate


def collect(path, features, split):
    x, y, where = [], [], []
    for r in files(path, split):
        with np.load(features / (r["name"] + ".npz")) as f:
            t = f["t"]
            x.append(f["z"].astype(np.float32))
        truth = np.zeros(len(t), bool)
        for a, b in r["intervals"]:
            truth |= (t >= a + 0.18) & (t <= b + 0.18)
        y.append(truth)
        where.append((r["name"], r["seconds"], r["intervals"], t))
    return (
        torch.from_numpy(np.concatenate(x)),
        torch.from_numpy(np.concatenate(y).astype(np.float32)),
        where,
    )


def data(z):
    v = z[:, 22:]
    return F.normalize(v, dim=1) * 32


def fit(head, xx, y, reg):
    net = nn.Linear(1024, 1)
    nn.init.zeros_(net.weight)
    nn.init.constant_(net.bias, -2.5)
    opt = torch.optim.LBFGS(
        net.parameters(), lr=1.0, line_search_fn="strong_wolfe", max_iter=60
    )
    mat = data(xx)

    def loss():
        opt.zero_grad()
        output = net(mat)[:, 0]
        cost = (
            F.binary_cross_entropy_with_logits(output, y)
            + reg * net.weight.square().sum()
        )
        cost.backward()
        return cost

    opt.step(loss)
    head[str(reg)] = net.state_dict()
    return net.eval()


def scores(p, y, metadata):
    records = []
    start = 0
    for key, seconds, intervals, t in metadata:
        records.append((key, seconds, intervals, t, p[start : start + len(t)]))
        start += len(t)
    assert start == len(p)
    return records, average_precision(p, y)


def get_prob(z, kind, state=None):
    if kind == "published":
        return z[:, 13]
    p = F.linear(data(z), state["weight"], state["bias"])[:, 0].sigmoid()
    return p if kind == "logistic" else (p * z[:, 13]).sqrt()


def run(args):
    folder = args.out
    if args.split == "dev":
        x, y, _ = collect(args.ami, args.features, "train")
        probes = {}
        for reg in (0.0002, 0.002, 0.02):
            fit(probes, x, y, reg)
        torch.save(probes, folder / "probes.pt")
        options = [("published", None)] + [
            (k, r) for k in ("logistic", "combined") for r in probes
        ]
        cutoffs = [
            0.01,
            0.025,
            0.05,
            0.10,
            0.15,
            0.20,
            0.25,
            0.30,
            0.35,
            0.40,
            0.45,
            0.5,
            0.55,
            0.60,
            0.65,
            0.70,
            0.75,
            0.80,
            0.85,
            0.90,
            0.95,
            0.975,
            0.99,
            0.995,
        ]
    else:
        probes = torch.load(folder / "probes.pt", map_location="cpu", weights_only=True)
        locked = json.loads((folder / "dev.json").read_bytes())["selected"]
        options = [(locked["method"], locked["reg"])]
        cutoffs = [locked["cutoff"]]
    x, y, where = collect(args.ami, args.features, args.split)
    rows = []
    for kind, reg in options:
        p = get_prob(x, kind, probes.get(reg)).numpy()
        records, ap = scores(p, y.numpy(), where)
        for c in cutoffs:
            rows.append(dict(method=kind, reg=reg, ap=ap, **evaluate(records, c)))

    def usable(r):
        return r["false_per_10min"] <= 1.0 and r["precision"] >= 0.8

    def select(rows):
        valid = [r for r in rows if usable(r)]

        def order(r):
            return (r["timely_long"], r["timely"], r["precision"], r["ap"])

        return (
            max(valid, key=order)
            if valid
            else max(rows, key=lambda r: (r["precision"], r["timely"]))
        )

    best = select(rows)
    for k in sorted({r["method"] for r in rows}):
        example = select([r for r in rows if r["method"] == k])
        print(k, {q: v for q, v in example.items() if q != "per_meeting"}, flush=True)
    obj = dict(
        passed=usable(best), selected=best, grid=rows if args.split == "dev" else []
    )
    (folder / (args.split + ".json")).write_text(json.dumps(obj, indent=2))
    print("Selected", best["method"], best["reg"], best["cutoff"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ami", type=Path)
    p.add_argument("features", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("split", choices=("dev", "test"))
    run(p.parse_args())
